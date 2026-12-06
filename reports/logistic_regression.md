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

## Logistic Regression: Comparison of Original Features, PCA, and LDA

We kept C=1 and used the same training and validation splits in all four
experiments to measure how the feature representation affected performance.

| Feature representation | Inputs to the classifier | Validation ROC-AUC | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|
| Original features after preprocessing | 162 | 0.798 | 0.403 | 0.497 |
| PCA | 39 | 0.783 | 0.334 | 0.436 |
| PCA | 100 | 0.797 | 0.408 | 0.502 |
| LDA | 1 | 0.795 | 0.381 | 0.480 |

The original features achieved the highest validation ROC-AUC (0.798).
Reducing the input to 39 PCA components lowered both ROC-AUC and recall.
With 100 components, PCA retained nearly the original ROC-AUC (0.797)
and achieved the highest F1 (0.502). LDA compressed the input to a single
component and achieved a ROC-AUC of 0.795, although recall fell to 0.381.

These results are reported separately from the hyperparameter-tuning
experiment, which selected C=0.1 using training cross-validation.

### PCA and LDA visualizations

![Explained variance and model performance by number of PCA components](../outputs/figures/pca_variance_and_k_classification.png)

![Training bookings projected onto the first two PCA components, colored by cancellation outcome](../outputs/figures/pca_2d_by_class_classification.png)

![Validation bookings projected onto the single LDA axis, grouped by cancellation outcome](../outputs/figures/lda_projection_classification.png)

We evaluated 39 PCA components because this was the smallest number needed
to retain at least 95% of the variance in the preprocessed training data.
We also evaluated 100 components because this setting achieved the highest
mean cross-validation ROC-AUC among the PCA component counts tested.