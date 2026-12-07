from xgboost import XGBRegressor

def build_xgboost(seed):
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=2,
    )

CATALOG = {
    "xgboost_regressor": (
        build_xgboost,
        False,
        "XGBoost regression baseline for ADR",
    ),
}