from xgboost import XGBClassifier

def train_baseline(X_train,y_train,seed=42):
    model=XGBClassifier(n_estimators=100,max_depth=6,learning_rate=0.1,objective="binary:logistic",eval_metric="logloss",random_state=seed,n_jobs=1)
    model.fit(X_train,y_train)
    return model
