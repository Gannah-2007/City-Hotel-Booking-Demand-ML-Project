
from sklearn.model_selection import RandomizedSearchCV
import json
from pathlib import Path
import pandas as pd
import joblib
def tune_xgboost(pipeline,X_train,y_train,cv,seed=42,quick=False):

    param_distribution = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5, 7]
    }

    search=RandomizedSearchCV(estimator=pipeline,param_distributions=param_distribution,n_iter=3 if quick else 20,scoring="f1",cv=cv,random_state=seed,n_jobs=1,verbose=1,refit=True)
    search.fit(X_train, y_train)

    mode = "quick" if quick else "full"

    output_dir = Path("outputs/tables")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(search.cv_results_)
    trials.to_csv(output_dir / f"xgboost_classification_trials_{mode}.csv",index=False)
    best_results = {
        "mode": mode,
        "training_rows": len(X_train),
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_)
    }

    with open(output_dir / f"xgboost_classification_best_{mode}.json", "w") as file:
        json.dump(best_results, file, indent=4)
    if not quick:
        model_dir = Path("artifacts/models")
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            search.best_estimator_,
            model_dir / "xgboost_classification_best.joblib"
        )

        print("\nFull XGBoost model saved.")

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV F1:")
    print(search.best_score_)
    return search
