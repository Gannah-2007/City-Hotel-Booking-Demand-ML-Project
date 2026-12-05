"""SVM for classification (Task B): baseline model.

Baseline = RBF-kernel SVC with library defaults (C=1, gamma="scale"), trained on the SAME preprocessed matrix as every other
scaled model (the runner builds the pipeline; `needs_scaling=True` below selects the scaled preprocessing).

Two practical decisions you will be asked about:

1. SCORES, NOT probability=True.  SVC(probability=True) runs an extra internal 5-fold fit and was 6x slower in our test
   (24.9 s against 4.1 s on 10,000 rows) with the SAME validation AUC (0.788). So the baseline uses the margin
   (decision_function) and `predict_proba` returns sigmoid(margin). ROC-AUC and PR-AUC depend only on the ranking, and the
   0.5 threshold on sigmoid(margin) is exactly the SVM decision boundary (margin = 0). The numbers are NOT calibrated
   probabilities; do not interpret them as "73% chance of cancelling" in the app (show the class and a risk level instead).
2. COST.  Training time grows roughly with the square of the number of rows: 3k rows 0.4 s, 10k rows 4 s, 33k rows 47 s.
"""
import numpy as np
from sklearn.svm import SVC

PARAM_PREFIX = "model__"          # name of the pipeline step that holds the classifier (see runner.build_pipeline)


class SVCScores(SVC):
    """SVC that also offers predict_proba = sigmoid(decision_function), so the shared runner and metrics code work unchanged."""

    def predict_proba(self, X):
        margin = self.decision_function(X)
        p1 = 1.0 / (1.0 + np.exp(-margin))
        return np.column_stack([1.0 - p1, p1])


# name -> (factory(seed), needs_scaling, description)     same layout as the other catalogs
CATALOG = {
    "svm_rbf": (lambda s: SVCScores(kernel="rbf", random_state=s), True,
                "SVM, RBF kernel, defaults (C=1, gamma='scale'); scores = sigmoid(margin), not calibrated probabilities"),
}
