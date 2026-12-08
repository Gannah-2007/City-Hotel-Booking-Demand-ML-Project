# XGBoost Regression for Hotel Room Rates

## Objective

We used XGBoost Regressor to predict the average daily rate (ADR) for a
city-hotel booking. We used mean absolute error (MAE) as the main metric
because it measures the average prediction error in the same units as ADR.

## Baseline and tuning

We first trained the baseline model using the project's regression pipeline.
We then used GridSearchCV with four chronological cross-validation folds
on the training data to compare four configurations. We tested maximum tree
depths of 3 and 6, each with 100 and 300 trees. We selected the configuration
with the lowest mean cross-validation MAE.

| Maximum tree depth | Number of trees | Mean training MAE | Mean CV MAE |
|---:|---:|---:|---:|
| 3 | 100 | 11.375 | 19.703 |
| 6 | 100 | 7.882 | 20.041 |
| 3 | 300 | 9.710 | 20.269 |
| 6 | 300 | 5.451 | 20.369 |

The selected model used a maximum depth of 3 and 100 trees. With 100 trees,
increasing the depth from 3 to 6 reduced training MAE from 11.375 to 7.882,
but increased CV MAE from 19.703 to 20.041. The deeper trees fitted the
training bookings more closely and made larger errors on later bookings
during cross-validation.

## Validation results

We evaluated the baseline and selected model on the same validation bookings.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Baseline XGBoost | 15.312 | 457.272 | 21.384 | 0.673 |
| Tuned XGBoost | 14.536 | 417.355 | 20.429 | 0.702 |

Tuning reduced the average absolute error in the predicted daily rate
by 0.776 price units, a 5.1% reduction relative to the baseline.
The selected model also had a lower RMSE and a higher R² on validation.

## Experiment outputs

- [Tuning trials](../outputs/tables/xgboost_tuning_trials.csv)
- [Tuned validation results](../outputs/tables/xgboost_tuned_results.csv)