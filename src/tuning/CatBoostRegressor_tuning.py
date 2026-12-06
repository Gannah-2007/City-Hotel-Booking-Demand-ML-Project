import json
from pathlib import Path
import pandas as pd
from catboost import CatBoostRegressor
import joblib
from sklearn.model_selection import RandomizedSearchCV

from src.regression.CatBoostRegressor import prepare_catboost_data

def tune_catboost(X_train,y_train,categorical_features,cv,seed=42,quick=False):
    X_train=prepare_catboost_data(X_train,categorical_features)

    model= CatBoostRegressor(loss_function="RMSE",random_seed=seed,verbose=0,allow_writing_files=False)

    param_distribution={
        "iterations":[300, 500],
        "depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "l2_leaf_reg": [1, 3, 5, 7, 9]
    }

    search=RandomizedSearchCV(estimator=model,param_distributions=param_distribution,n_iter=2 if quick else 20,scoring="neg_mean_absolute_error",cv=2 if quick else cv,random_state=seed,n_jobs=1,verbose=1,refit=True)
    search.fit(X_train,y_train, cat_features=categorical_features)

    mode = "quick" if quick else "full"
    output_dir = Path("outputs/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    trials = pd.DataFrame(search.cv_results_)
    trials.to_csv(
        output_dir / f"catboost_regression_trials_{mode}.csv",
        index=False
    )
    best_results = {
        "mode": mode,
        "training_rows": len(X_train),
        "best_params": search.best_params_,
        "best_cv_mae": float(-search.best_score_)
    }

    with open(output_dir / f"catboost_regression_best_{mode}.json", "w") as file:
        json.dump(best_results, file, indent=4)
    if not quick:
        model_dir = Path("artifacts/models")
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            search.best_estimator_,
            model_dir / "catboost_regression_best.joblib"
        )
        print("\nFull CatBoost model saved.")



    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV MAE:")
    print(-search.best_score_)
    return search
