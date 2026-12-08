## Logistic Regression baseline

The model used C=1 and a decision threshold of 0.5.
On validation data, accuracy was 73.3%, precision was 64.9%,
recall was 40.3%, F1 was 0.497, and ROC-AUC was 0.798.
The model correctly flagged about 40 out of every 100 actual cancellations.

## Hyperparameter tuning

I used GridSearchCV with four chronological cross-validation folds to compare
eight configurations. I tested C values of 0.01, 0.1, 1, and 10, each with
class_weight set to None or balanced. The selection criterion was mean CV ROC-AUC.

The selected configuration was C=0.1 with class_weight=None, with a mean CV
ROC-AUC of 0.729. On the separate validation set, ROC-AUC increased slightly
from 0.798 to 0.800. Accuracy remained 0.733 to three decimal places. At the
0.5 threshold, recall decreased from 0.403 to 0.397 and F1 from 0.497 to
0.494. Tuning therefore slightly improved ranking but did not improve
cancellation detection at this threshold.

