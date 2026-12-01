import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)


def regression_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, pred)}


def classification_metrics(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC_AUC": roc_auc_score(y, proba), "PR_AUC": average_precision_score(y, proba)}


def confusion(y, proba, threshold=0.5):
    return confusion_matrix(y, (proba >= threshold).astype(int))
