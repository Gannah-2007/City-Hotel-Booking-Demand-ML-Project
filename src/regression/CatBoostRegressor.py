
from catboost import CatBoostRegressor

def prepare_catboost_data(X,categorical_features):
    X=X.copy()
    for column in categorical_features:
        X[column]=X[column].fillna("Unknown").astype(str)
    return X

def train_baseline(X_train,y_train,categorical_features,seed=42):

    X_train=prepare_catboost_data(X_train,categorical_features)
    model= CatBoostRegressor(iterations=500,depth=6,learning_rate=0.05,loss_function="RMSE",l2_leaf_reg=3,random_seed=seed,verbose=0,allow_writing_files=False)

    model.fit(X_train,y_train,cat_features=categorical_features)

    return model
