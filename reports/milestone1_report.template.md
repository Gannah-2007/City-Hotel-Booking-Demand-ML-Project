# CSE382 – End-to-End ML Project: Milestone 1 Progress Report

**City Hotel Booking Demand (H2): Regression (ADR), Classification (IsCanceled), Clustering**

| | |
|---|---|
| Repository | TODO: GitHub URL |
| Submitted commit SHA | TODO |
| Team | TODO: names, IDs, GitHub accounts (see Section 9) |

---

## 1. Summary of completed work

| Milestone 1 requirement | Status | Where |
|---|---|---|
| Repository, modular structure, environment setup and run instructions | Done | `README.md`, Section 8 |
| Load and verify `H2.csv`; data understanding and EDA | Done | Section 2 |
| Prediction points, task-specific features, leakage risks (regression, classification, clustering) | Done | Section 3 |
| Reproducible train / validation / test and cross-validation strategy | Done | Section 4 |
| Reusable preprocessing pipelines fitted on training data only | Done | Section 5 |
| Initial untuned experiments: regression, classification, clustering | Done | Section 6 |
| Preliminary leakage audit | Done | Section 3 |
| Plan for remaining models, tuning, PCA/LDA, application | Done | Section 7 |

The final test set was **not used** for any decision or evaluation in this milestone; it is locked in code
(`Splits.test` raises `PermissionError`) and checked by a test and by the audit.

Two findings shaped the work and are described in detail below: 33% of the file consists of exact duplicate rows
(Section 2.3), and the `PreviousCancellations` counter is contaminated by the outcome (Section 3.4). Three further results
came from the extended analyses: every preprocessing default is backed by an ablation study (Section 5.2), same-month ADR rose
about 14% from 2016 to 2017 and the `Agent` mix shifted strongly (Section 2.7), and the leakage audit now checks the
duplicate-handling decision and the feature-set variants (Section 3.5).

---

## 2. Data understanding and EDA

### 2.1 Dimensions, types and verification

`H2.csv` has 79,330 rows and 31 columns. The column labels and order match the 31 source labels of the specification
exactly, and arrivals span 2015-07-01 to 2017-08-31 (verified by `python main.py verify`).

{{table:dataset_overview}}

Of the 31 columns, 18 are numeric and 13 are text (`Agent`, `Company` and the date column included, because of the padded strings) (the full inventory with ranges is in
`outputs/tables/variable_profile.csv`; numeric summary statistics in `summary_numeric.csv`).

### 2.2 Hidden missing values and padding

The file contains two traps that a plain `isna()` does not reveal: text columns are **space-padded** (so `'BB       '`
differs from `'BB'`) and missing values in `Agent` and `Company` are the **padded string `NULL`**, which pandas does not
convert to NaN.

{{table:hidden_missing_and_padding}}

After cleaning, the real missingness is:

{{table:missing_values}}

{{fig:fig01_missing_cardinality|Missing values after cleaning (left) and category cardinality (right)}}

Handling (all deterministic constants, not learned from data):

* `Agent` missing (10.2%) → level `NoAgent`: a missing agent means a direct booking, so it is information.
* `Company` is 95% missing → the identifier is dropped and replaced by the flag `HasCompany`.
* `Country` missing (24 rows) → level `Unknown`. `Children` missing (4 rows) → 0 (the mode, 96% of rows).
* High-cardinality columns (`Agent` 224 levels, `Country` 166) are one-hot encoded with **rare levels (fewer than 30 training
  rows) pooled** into one `infrequent` column. This pooling is fitted inside the pipeline on training rows only.

### 2.3 Duplicates

25,902 rows (32.7%) are exact duplicates across all 31 columns. They are much more common among cancelled bookings than
among stays, so removing them changes the base rate substantially (41.7% cancelled with duplicates, 30.0% without).

{{table:duplicates_summary}}

**Decision: drop exact duplicates.** There is no booking identifier, so we cannot prove that a duplicate is the same booking
entered twice rather than two genuine identical bookings (for example two rooms for one group). We drop them because
(a) otherwise a record and its twin can fall on opposite sides of a split and inflate scores (a random split on the data with duplicates gives AUC 0.923 versus 0.844 after de-duplication, Section 3.5), and (b) the large over-representation of
duplicates among cancellations (for example in the `Non Refund` deposit group, where about 93% of the rows are duplicates)
would otherwise distort the learned patterns. Because this choice changes the base rate, it is stated as a limitation and
can be switched off in `config.yaml` (`data.drop_exact_duplicates`).

The duplicates are not a random sample of bookings. Among arrivals before the test period they differ clearly from unique
bookings (long lead times with a second peak near 280 days, dominated by the `Groups` and `Offline TA/TO` segments, 47% `Non
Refund` deposits against 1.6%, and a cancellation rate of 66% against 29%):

{{table:duplicates_profile}}

{{fig:fig12_duplicates_profile|Exact duplicates versus unique bookings (arrivals before the test period)}}

The sensitivity is measured in Section 3.5 (experiments I and J): keeping duplicates in both training and validation inflates
the chronological AUC from 0.822 to 0.888, while keeping them in training only leaves the honest validation AUC unchanged
(0.822), so dropping them costs nothing and removes the inflation.

### 2.4 Invalid and unusual values

{{table:invalid_or_unusual}}

Decisions (rules defined without looking at the target, applied once to all data, logged in `row_filtering.csv`):

| Observation | Decision | Reason |
|---|---|---|
| Zero guests | drop (154 rows after de-duplication) | a booking for nobody is invalid |
| ADR = 5,400 (next largest 510) | drop (1 row) | entry error |
| Zero nights (every such row also has ADR = 0) | drop (231 rows) | 94% of them are `Check-Out` stays of zero nights, which is impossible; all have ADR 0 and only a 5.6% cancellation rate: administrative records that would also form a meaningless micro-cluster. The rule uses the night counts only, never the status |
| ADR = 0 outside the `Complementary` segment | drop **for the regression task only** (263 rows) | a missing price is not a real ADR label |
| `Undefined` segment / channel (4 rows) | keep, pooled as rare level | too few rows to matter |
| `ArrivalDateWeekNumber` disagrees with the ISO week of the date in about half of the rows | do not use; derive `ArrivalWeekOfYear` from the date | the column is not reproducible from the date |

{{table:row_filtering}}

### 2.5 Distributions, skew and outliers

All modelling-related distributions below use the **training split only**.

{{fig:fig02_numeric_distributions|Distributions of the numeric modelling features (training split)}}

{{fig:fig05_categorical_distributions|Share of rows per category (training split)}}

Many count variables are zero-inflated (`Babies`, `Children`, `PreviousCancellationsAdj`, `DaysInWaitingList`): they are
almost always 0, which a log transform cannot fix; capping the extremes helps. Categorical columns are dominated by a few
levels (for example `Online TA`, `BB` meals, `Transient` customers).

{{table:skew_outliers}}

{{fig:fig03_skew_log_transform|Skewness before and after log1p (training split)}}

{{fig:fig04_outliers|Box plots and share of values beyond 1.5 IQR (training split)}}

Conclusions: `LeadTime`, `TotalNights`, `StaysIn*` respond well to `log1p` (skew within about ±0.8).
**ADR is deliberately not log-transformed**: its raw skew of 23 was caused by a single entry of 5,400; after removing it the
skew is 0.77, and `log1p` makes it worse (−5.2) because the zero-price complementary stays become a long left tail. Extreme
but plausible values (lead time up to 629 days, stays up to 48 nights) are kept and only capped inside the scaled-model
pipeline at the training 99.9th percentile. **ADR as an input feature (classification) is winsorised the same way** in scaled
pipelines (limit about 279); as the regression target it is never clipped.

Outliers in ADR are **segment-specific**, not global: a 300 night is ordinary for `Direct` and `Online TA` but extreme for
`Groups` or `Corporate`, where 8.7% and 3.3% of rows already lie beyond the within-segment 1.5 IQR fence. A single global
fence would therefore either keep implausible group rates or delete legitimate direct bookings. Decision: keep all rows, never
alter the target, and let tree models handle the heterogeneity; scaled models see the globally winsorised feature.

{{table:adr_outliers_by_segment}}

{{fig:fig17_adr_outliers_by_segment|ADR by market segment with the global winsorising limit (regression training rows)}}

### 2.6 Relationship with the targets

{{fig:fig06_cancellation_by_category|Cancellation rate per category (training split; dashed line = overall rate)}}

Cancellation rises steadily with lead time (11% for bookings made within a week, 40% at 6 to 12 months and 77% beyond one year, a small group), is higher
for `Online TA` and `Groups` than for `Corporate` and `Direct`, and differs strongly by country. Almost all `Non Refund`
bookings are cancelled (96% in the training split, from only 557 rows).

{{fig:fig07_adr_analysis|ADR (regression target): distribution, seasonality, segment and room-type effects (training split)}}

ADR shows clear seasonality (summer peak), strong room-type and segment effects, and a level that drifts over time. This
non-stationarity is one reason for the chronological split, and a limitation for any model that must extrapolate.

{{table:correlation_with_target}}

{{fig:fig08_correlation|Spearman correlation of the booking-time numeric features and IsCanceled (training split)}}

`LeadTime` is the strongest monotone numeric signal (about 0.20). All numeric correlations are weak (|rho| ≤ 0.21), so much of the
predictive power must lie in the categorical variables and in interactions. Strongly correlated pairs are expected from
construction (`TotalGuests`/`Adults`, `TotalNights`/`StaysInWeekNights`) or from definition (`IsRepeatedGuest` /
`PreviousBookingsNotCanceled`):

{{table:correlated_pairs}}

### 2.7 Extended analyses (training split, or train + validation for time views)

**Categorical association.** Cramér's V (bias-corrected; `Country` and `Agent` grouped to their top 15 levels) shows which
categoricals carry signal about cancellation (`Agent` 0.24, `DepositType` 0.20, `MarketSegment` 0.19, `Country` 0.18) and which
are redundant with each other (`MarketSegment`–`DistributionChannel` 0.75, `MarketSegment`–`Agent` 0.62). The redundancy is
harmless for trees but matters for linear models and for the PCA/LDA experiments.

{{table:cramers_v_with_target}}

{{table:cramers_v_redundant_pairs}}

{{fig:fig13_cramers_v|Cramér's V between the categorical features and IsCanceled (training split)}}

**Mutual information and Spearman correlation** (against both targets) complement the linear correlations of Section 2.6.
Mutual information is inflated for high-cardinality columns (`Agent`, `Country`) and is used to rank, not to select.

{{fig:fig14_dependence_with_targets|Mutual information with IsCanceled and ADR, and Spearman correlation with ADR (training split)}}

**Temporal trends.** Level shifts in the cancellation rate, ADR, lead time and the deposit mix over time are what a random
split would hide and what justifies the chronological protocol (test months are excluded from this figure).

{{fig:fig15_temporal_trends|Monthly trends, train + validation}}

**Train → validation drift.** Population Stability Index and Kolmogorov–Smirnov statistics compare the validation months
(Jan–Apr 2017) with the **same calendar months of training** (Jan–Apr 2016): comparing against all of training would report
pure seasonality as drift (`ArrivalMonth` PSI above 6). The cancellation rate rises from 26.6% to 32.8%, and:

{{table:drift_train_vs_val|feature,kind,psi_seasonal,psi_all_train,ks_stat,verdict}}

{{table:drift_targets}}

{{fig:fig18_drift_train_vs_val|Seasonally matched PSI per feature (validation only)}}

Consequences: (1) `Agent` has a major shift (PSI 0.46), which is why target-encoding it did not help (Section 5.2);
(2) same-month ADR rose from 92.1 to 105.4, a price-level trend that tree models cannot extrapolate, which is why a year
feature helps the regression (Section 5.2); (3) `LeadTime`, `Country` and `CustomerType` show moderate drift and should be
watched when the final test set is evaluated.

**PCA preview** (Milestone 2 groundwork, fitted on training rows of the scaled matrix): 14 components explain 80% of the
variance, 26 explain 90%, 39 explain 95% and 74 explain 99% of the 162-column matrix. The slow decay confirms that the one-hot
representation is high-dimensional with weakly correlated columns, so PCA is expected to help distance-based models more than trees.

{{table:pca_components_needed}}

{{fig:fig16_pca_preview|Scree plot and cumulative explained variance (training split)}}

---

## 3. Prediction points, feature choices and preliminary leakage audit

### 3.1 Prediction / analysis points

| Task | Target | Assumed point in the booking lifecycle |
|---|---|---|
| Classification | `IsCanceled` | the moment the booking is created: nothing that happens afterwards (amendments, payments, cancellation, check-in) may be used |
| Regression | `ADR` | the moment the booking is quoted or created: the price must be predictable from what the customer asks for |
| Clustering | none | booking time: segments are described by what is known when the booking is made; no outcome is supplied |

### 3.2 Decision for every source column

Every one of the 31 source columns has an explicit decision in `config.yaml` (an automated check fails otherwise). The
columns that are **not** used as-is are:

{{table:leakage_register|column,risk,classification,regression,clustering,reason}}

All other source columns (`LeadTime`, the stay/guest counts, `Meal`, `MarketSegment`, `DistributionChannel`,
`IsRepeatedGuest`, `PreviousBookingsNotCanceled`, `ReservedRoomType`, `CustomerType`, the arrival calendar columns, plus
`Country`, `Agent`, `DepositType`, `DaysInWaitingList`, `ADR` where noted) are known at the prediction point and are used.
Derived features are limited to deterministic, row-wise, reproducible ones: `TotalNights`, `TotalGuests`, `HasKids`,
`HasCompany`, `HasAgent`, `WeekendNightRatio`, `PreviousCancellationsAdj`, `ArrivalMonth`, `ArrivalDOW`, `ArrivalWeekOfYear` and the
cyclical `MonthSin/Cos`, `WeekSin/Cos`. Which of these enter a model is decided by the ablation in Section 5.2. A **build-time
guard** refuses any forbidden column (or any derived feature built from one) when a feature list is requested.

### 3.3 Leakage risks per task

**Classification (IsCanceled).**

* *Direct*: `ReservationStatus` (a deterministic function of the target) and `ReservationStatusDate` (the cancellation date
  for cancelled bookings, the departure date otherwise). Adding either gives validation AUC 1.000 (Section 3.5).
* *Indirect*: `AssignedRoomType` (only assigned at check-in: cancelled bookings keep the reserved room, while room changes happen
  almost only for stays; 1.3% of cancelled bookings have a mismatch versus 14.7% of stays, so the cancellation rate is 45%
  when the rooms match and 6% when they differ) and `RequiredCarParkingSpaces` (0 for every cancelled booking).
* *Temporal*: `BookingChanges` and `TotalOfSpecialRequests` accumulate after the booking is made and differ strongly by
  outcome.
* *Counter contamination*: `PreviousCancellations` (Section 3.4).

{{fig:fig10_leakage_evidence|Evidence for the leakage-prone columns (all rows; structural evidence only)}}

**Regression (ADR).** `IsCanceled` and `ReservationStatus*` are outcomes unknown at booking time. `AssignedRoomType` is
decided at check-in and reflects upgrades after booking; `BookingChanges`, `TotalOfSpecialRequests` and
`RequiredCarParkingSpaces` accumulate after booking and amendments change the final price. Note that the paper defines ADR
from total lodging transactions divided by nights, so the recorded label can itself include later amendments: this is label
noise that we cannot remove, not leakage in the features. `DaysInWaitingList` is known when the booking is confirmed and is
kept as a borderline feature.

**Clustering.** No outcome, status, post-booking or amendment column may shape the clusters. `DepositType` is excluded
because `Non Refund` is a near-proxy for cancellation and would make the segments depend on an answer that should not be
supplied. `PreviousCancellationsAdj` replaces the contaminated counter. `Country` and `Agent` are excluded because
high-cardinality identifiers are meaningless in a distance metric. The clustering is fitted on all cleaned rows (it uses no
label, as the specification allows for K-Means); if cluster ids were ever used as an input feature of a supervised model the
clustering would have to be re-fitted on the training split only. The cancellation rate per cluster is reported post hoc for
interpretation and is never used to fit or choose parameters.

### 3.4 Finding: `PreviousCancellations` is contaminated by the outcome

For guests flagged `IsRepeatedGuest = 0`, a non-zero `PreviousCancellations` is logically impossible, yet 686 such bookings
exist (563 in 2015, 123 in 2016) and **99.9% of them are cancelled**. Repeated guests with previous cancellations cancel at
28%, essentially the base rate.

{{table:previous_cancellations_contamination}}

{{table:leakage_previous_cancellations_by_split}}

{{fig:fig11_previous_cancellations|Cancellation rate by history group (train + validation rows)}}

The artefact is entirely inside the training period (none in validation), so it does not change the validation score
(AUC 0.822 with the raw counter and 0.822 with the repaired one), which is exactly why a validation score alone would
never reveal it. It does matter in two places: cross-validation inside the training set, and the clustering, where the first
version of K-Means built an entire 761-booking "cluster" (98% cancelled) out of this artefact. **Repair rule:**
`PreviousCancellationsAdj = PreviousCancellations` only when `IsRepeatedGuest = 1`, otherwise 0. The rule uses booking-time
columns only. The raw counter is excluded from every task.

### 3.5 Preliminary audit results

Automated checks (`python main.py audit`, all passing):

{{table:leakage_audit_checks|task,check,result,detail}}

Single-feature scan (a tiny model per column, scored on validation): it catches only the **direct** leaks.

{{table:leakage_single_feature_scan_classification}}

Incremental experiments, validation ROC-AUC for classification (the same gradient-boosting model, one group of suspicious
columns added at a time, plus split-protocol experiments with clean features):

{{table:leakage_experiments_classification}}

For **regression** the same experiment shows no measurable gain from any suspicious column (R² stays between 0.683 and 0.685):

{{table:leakage_experiments_regression}}

Interpretation:

* For classification, the temporal and indirect candidates add 0.028 to 0.041 AUC (0.822 → 0.850 → 0.863) and the direct
  ones give a perfect score; a perfect score is a red flag, never a success. The single-feature scan flags only the direct
  leaks (AUC 1.000); the indirect and temporal ones look harmless alone (0.51 to 0.58), so they must be found by reasoning
  about **when the information exists**, not by a statistical test.
* For regression, no score exposes the candidates: they are excluded on timing and meaning, which is exactly the kind of
  risk that cannot be seen from a metric.
* Split protocol matters even with clean features: a random hold-out with duplicates kept gives AUC 0.923, de-duplicated
  random gives 0.844, and the honest chronological validation gives 0.822. Even under the chronological split, keeping
  duplicates in training **and** validation gives 0.888 (experiment I), whereas keeping them in training only leaves the honest
  validation AUC at 0.822 (experiment J): the de-duplication decision removes inflation without costing accuracy.

Feature-set variants (same model, validation score). `strict` drops the borderline columns (`DaysInWaitingList`, and `ADR` for
classification); `borderline` adds `TotalOfSpecialRequests`; `extended` adds the cyclical and flag features:

{{table:feature_variants_classification}}

{{table:feature_variants_regression}}

For classification the `strict` set scores almost the same as `default` (0.820 against 0.822), so `ADR` and `DaysInWaitingList` add nothing and could be
dropped at no cost to reduce leakage risk; `borderline` gains 0.021 AUC from `TotalOfSpecialRequests` alone, which quantifies
exactly what that column would leak.

### 3.6 How the stages are kept separate

| Stage | Data it may see | Enforced by |
|---|---|---|
| Row rules (duplicates, zero guests, ADR entry error) | all rows, target-independent only | `src/data/loader.py`; documented, logged |
| Deterministic features (totals, calendar, flags) | row-wise only | `src/features/builders.py` (nothing learned) |
| Imputation medians, winsorising limits, scaling, one-hot levels, rare-category pooling, target-encoding statistics (if enabled) | **training rows only** | scikit-learn `Pipeline`; tests and audit compare the fitted statistics with train-only values |
| Model selection / cross-validation | training split, expanding window | `TimeSeriesSplit` |
| Model comparison | validation split | `src/evaluation/runner.py` |
| PCA / LDA, hyper-parameter tuning (Milestone 2) | fitted as pipeline steps inside training folds only | planned; same pipeline mechanism |
| Final evaluation | test split, **once** | `Splits.test` raises `PermissionError` until `split.test_locked: false` |

---

## 4. Train / validation / test strategy

The data is a time series (2015-07 to 2017-08) whose cancellation rate and price level drift over time, so the split is
**chronological by arrival date**. A random split would let the model see the future and neighbouring bookings of every test
row.

{{table:split_summary}}

{{fig:fig09_time_split|Temporal split by arrival date (cancellation rate shown for train + validation only)}}

* **Train**: arrivals before 2017-01-01 (covers every season at least once). **Validation**: 2017-01 to 2017-04, used for model
  comparison. **Test**: 2017-05 to 2017-08, locked until the final evaluation.
* **Cross-validation** inside the training set uses an expanding window (`TimeSeriesSplit`, 4 folds): always train on the past,
  validate on the next block.
* The regression task uses the same dates on a frame from which 263 missing-price rows were removed
  (train 32,806, validation 8,707, test 11,266 rows; classification 33,028 / 8,726 / 11,288).
* Seed 42 everywhere. Known limitation: some validation bookings were made before the training cut-off, so the outcomes of
  the last training stays were not fully known when they were booked. This optimism is expected to be small and will be
  examined in Milestone 2.

---

## 5. Preprocessing pipelines

All fitted steps are inside scikit-learn pipelines so that they are learned on training rows only and re-learned in each
cross-validation fold. A build-time guard (Section 3.2) prevents a forbidden column from entering any pipeline.

### 5.1 Preprocessing by model family

The treatment follows what each model family needs (specification Section 6: scale "where required by the selected model"):

{{table:preprocessing_by_model_family}}

Implementation details: median imputation → winsorising at the training 99.9th percentile → `log1p` for the skewed count columns
→ standardisation; `ADR` (as a feature) is winsorised but not log-transformed; one-hot encoding pools levels with fewer than
30 training rows into an `infrequent` column and maps unseen levels there. Optional target encoding (`TargetEncoder`, internally
cross-fitted, smoothed, unseen level → training mean) is implemented and audited but **off by default** (Section 5.2).
The default feature sets have 26 features for classification, 24 for regression and 10 for clustering (`config.yaml`).

### 5.2 Ablation study: every default is justified

Each candidate change was compared with the original Milestone-1 feature set under one protocol (expanding-window CV inside
training plus validation, never test) and two model families (gradient boosting as the tree model, logistic / ridge regression as
the linear model). **Adoption rule: a change becomes a default only if it lowers no headline score** (CV and validation, both families).

Classification (ROC-AUC):

{{table:preprocessing_ablation_classification|variant,target_encoded,tree_cv_AUC,tree_val_AUC,linear_cv_AUC,linear_val_AUC}}

Regression (R², MAE on validation):

{{table:preprocessing_ablation_regression|variant,target_encoded,tree_cv_R2,tree_val_R2,tree_val_MAE,linear_cv_R2,linear_val_R2,linear_val_MAE}}

Outcome:

* **Target encoding of `Country` and `Agent` is not adopted.** For classification it lowers validation AUC (gradient boosting 0.8232 → 0.8183 and logistic regression 0.7976 → 0.7795 for both columns), because their cancellation rates drift over time (Section 2.7). For regression it helps the tree model
  but hurts the linear model, so it fails the rule.
* **Cyclical month / week encodings are not adopted.** On validation they are equal to the categorical month, but on the early
  expanding-window folds (training on Jul–Dec 2015 only) half a sine cycle extrapolates badly (linear CV R² 0.33 → 0.08). They stay
  available as the `extended` variant.
* **`HasAgent` and `WeekendNightRatio` are kept for classification but are neutral** (all four scores within ±0.001), so they are
  candidates for removal; they are not used for regression (mixed).
* **`ArrivalWeekOfYear` is dropped for regression**: it is redundant with the month and a poor linear numeric (CV R² 0.42 → 0.45
  for trees and 0.33 → 0.40 for the linear model).
* **`ArrivalDateYear` is added for regression**: it is known at booking time, and it captures the ~14% price-level rise that trees
  cannot extrapolate. Linear validation R² rises from 0.664 to 0.723 (MAE 15.5 → 14.2) while the tree changes little (validation R² −0.002, CV +0.012).
  Caveat: a linear model extrapolates this trend linearly, so it must be re-trained as new years arrive, and the per-month check in Section 6.4 shows that the gain comes from April alone (January–March get worse), so the feature is optional.

---

## 6. Initial untuned experiments

Protocol (identical for every model): fit on the training split, 4-fold expanding-window cross-validation inside the training
split, evaluation on the validation split. Hyper-parameters are library defaults (baseline); the only change is turning off
the internal early-stopping split of gradient boosting so the baseline is deterministic. The test set is not touched.

### 6.1 Regression (target ADR)

{{table:baseline_regression_results|model,cv_MAE_mean,cv_MAE_std,cv_RMSE_mean,cv_R2_mean,val_MAE,val_MSE,val_RMSE,val_R2,fit_time_s}}

* All real models beat the mean predictor (validation R² 0.00) by a wide margin. **Linear regression has the best overall validation score** (but see Section 6.4: the win comes from April alone)
  (MAE 14.2, RMSE 19.7, R² 0.723), ahead of gradient boosting (MAE 15.0, RMSE 20.9, R² 0.688): the price is largely additive in
  room type, season, party size and, thanks to `ArrivalDateYear`, a linear year trend that trees cannot extrapolate into 2017. The
  fully grown decision tree overfits (R² 0.49).
* The cross-validation scores are lower and noisier than the validation scores (for example R² 0.47 versus 0.69 for gradient
  boosting, standard deviation 0.17). The reason is the expanding window: the first folds train on only 6 to 12 months and have
  never seen a full seasonal cycle. The CV mean is therefore pessimistic and should be read together with the per-fold spread.
  On CV gradient boosting leads (0.465 versus 0.404), so the two evaluation protocols disagree on the ranking; Milestone 2 will
  report both and choose the deployed model by a stated criterion.
* The target is left untransformed in the baseline (a log target is unsuitable because of the zero-price complementary
  stays); a target-transform experiment is planned.

### 6.2 Classification (target IsCanceled)

{{table:baseline_classification_results|model,cv_ROC_AUC_mean,cv_ROC_AUC_std,cv_F1_mean,val_Accuracy,val_Precision,val_Recall,val_F1,val_ROC_AUC,val_PR_AUC,fit_time_s}}

Validation confusion matrices (rows = actual, columns = predicted, threshold 0.5):

Gradient boosting:

{{table:confusion_matrix_val_hist_gradient_boosting}}

Logistic regression:

{{table:confusion_matrix_val_logistic_regression}}

* 32.8% of validation bookings are cancelled, so the majority-class rule already scores 67.2% accuracy; accuracy alone is
  misleading and ROC-AUC / PR-AUC (PR-AUC baseline 0.328) are the primary criteria.
* Gradient boosting is best (AUC 0.823, PR-AUC 0.676), then logistic regression (0.798). Gaussian Naive Bayes reaches the
  highest recall (0.766) but with poor precision (0.453) and AUC 0.70, because its independence assumption is violated by
  the correlated and one-hot features. The unpruned decision tree overfits (AUC 0.640).
* At the default 0.5 threshold the best models catch only 40% to 48% of cancellations. Because missed cancellations and
  false alarms have different costs, the decision threshold will be chosen on cross-validation / validation (never on test)
  in Milestone 2.
* Cross-validation AUC (0.74 ± 0.07 for gradient boosting) is lower and noisier than validation for the same expanding-window
  reason as in regression.

### 6.3 Clustering (K-Means baseline)

Features (booking-time only): `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `PreviousCancellationsAdj`,
`PreviousBookingsNotCanceled`, `IsRepeatedGuest`, `HasKids` (numeric, log1p-transformed where skewed and standardised) and
`MarketSegment`, `CustomerType` (one-hot): 53,042 rows × 20 matrix columns. Baseline configuration: scikit-learn default
k = 8, `n_init` = 10. Silhouette is computed on a fixed 10,000-row sample (it is quadratic in the number of rows);
Davies–Bouldin and Calinski–Harabasz use all rows.

{{table:baseline_clustering_results}}

Preliminary investigation of the number of clusters (internal criteria only; no label is used):

{{table:kmeans_k_sweep|k,inertia,silhouette,davies_bouldin,calinski_harabasz}}

{{fig:cluster_k_selection|Elbow, silhouette and Davies–Bouldin versus the number of clusters}}

The silhouette is highest at k = 2 (0.69) and k = 3 (0.43) and then settles near 0.2 to 0.3, with a local optimum at k = 5
(0.272) among k ≥ 4. The very high value at k = 2 probably reflects a small, extreme group rather than meaningful
segments: the PCA view below shows the two repeated-guest clusters (2 and 5) on an isolated arm far from a dense,
overlapping main body, so a two-cluster solution can score well simply by separating them from everything else. This will be
verified in Milestone 2 before any k is chosen. The baseline k = 8 is deliberately not
tuned here.

{{fig:cluster_pca_baseline|K-Means baseline (k = 8) in the first two principal components (10,000-row sample)}}

Cluster profile in original units (the last column is shown post hoc for interpretation only):

{{table:kmeans_baseline_cluster_profile}}

Interpretation of the k = 8 baseline: (4) 29% long-lead online bookings with long stays (4.8 nights) at an average rate;
(1) 18% long-lead short stays at an average rate; (0) 16% high-rate (ADR 160) online bookings with a medium lead time;
(6) 13% last-minute bookings (3 days of lead time) with a low post-hoc cancellation rate (12%); (7) 11% solo travellers;
(3) 10% families (`HasKids` = 1, 3.3 guests, ADR 151); (2) and (5) are small repeated-guest groups (2.2% and 0.7%), mostly
corporate, with short lead times and low cancellation (12%). After the repair of `PreviousCancellations` no cluster
is an artefact of the outcome (the post-hoc cancellation rate lies between 12% and 38% in all clusters). The low silhouette
(0.20) shows the segments overlap and are not sharply separated, which is typical of mixed booking data; DBSCAN, GMM and
hierarchical clustering with parameter optimisation follow in Milestone 2.

---

### 6.4 Is validation a fair preview of the test months? (season-robustness check)

Validation covers Jan–Apr 2017 and the locked test set covers May–Aug 2017, so the two periods have **different seasons**.
This gap cannot be removed with the available data, but it can be measured using validation only. Each model is scored
separately for every validation month and compared with a seasonal baseline built from training rows only (regression: mean ADR
of the same calendar month in training; classification: the training cancellation rate of that month, scored by Brier skill, and
`LeadTime` used alone as a score).

{{table:validation_by_month_classification}}

{{table:validation_by_month_regression}}

{{fig:fig19_validation_by_month|Validation performance per month and against the seasonal baselines}}

* **Classification is season-robust.** Gradient-boosting AUC stays between 0.81 and 0.85 in every month, it beats the
  `LeadTime`-only score (0.62–0.72) and the monthly-rate baseline (Brier skill 0.25–0.38) in every month, and it ranks above
  logistic regression in every month. Recall at the 0.5 threshold varies more (0.37 to 0.55), so the threshold, not the ranking,
  is the part that depends on the season.
* **Regression is not season-robust, and the overall validation score hides it.** Gradient boosting is clearly better in
  January–March (MAE 10.2–11.4 against 13.0–17.0 for linear regression) but fails in April (MAE 24.3, R² 0.48), the month in
  which the mean ADR jumps to 129.8 from 91.7–96.6 in the previous months and from 105.0 in April 2016. The overall win of
  linear regression (MAE 14.2 against 15.0) comes entirely from that one month.
* **`ArrivalDateYear` is a trade-off, not a free gain.** Without it both models fail in April (MAE 23.9 and 24.2). With it the
  linear model gets April right (MAE 13.0) but becomes worse in January–March (for example 11.4 → 13.4 in January). The
  +0.06 R² reported in Section 5.2 therefore rests on a single month with a 24% year-on-year price jump (partly Easter timing),
  and it should not be read as evidence that the trend will continue into May–August.
* **Consequences for Milestone 2.** (1) Select the regression model with expanding-window cross-validation and these per-month
  results, not with the overall validation score. (2) Treat `ArrivalDateYear` as optional and report the model with and without
  it. (3) Re-train the chosen model on training + validation before the single test evaluation, so that it has seen spring prices.
  (4) Report test results per month and against the same baseline, so that a higher MAE caused by higher summer prices is not
  mistaken for a worse model.

---

## 7. Plan for Milestone 2

| Area | Planned work |
|---|---|
| Regression | add K-Nearest Neighbours, Random Forest, SVR (RBF kernel), MLP and XGBoost (or keep sklearn boosting if XGBoost is unavailable); tune **every** selected model with a documented search space on cross-validation (not on test); target-transform experiment; per-fold CV reporting |
| Classification | re-test target encoding for KNN / SVM (distance models suffer most from 160+ one-hot columns); add K-Nearest Neighbours, Random Forest, SVM (RBF kernel), MLP and XGBoost; tune every selected model (metric: ROC-AUC / PR-AUC); choose the decision threshold on validation; a stated model-selection criterion; confusion matrices and ROC / PR curves |
| PCA and LDA | PCA on the scaled one-hot representation (preview in Section 2.7) with a justified component count; at least two supervised models with and without PCA; LDA on the classification task; original vs PCA vs LDA for at least one classifier, all as pipeline steps |
| Clustering | add Agglomerative (sampled, with a dendrogram), DBSCAN and GMM; optimise each by silhouette / Davies–Bouldin / BIC (no labels); justify k; sensitivity runs with `DepositType` and with Country / Agent groups |
| Leakage audit | final report section for all three tasks (the de-duplication sensitivity and feature-variant ablation are already done, Section 3.5); consider switching classification to the `strict` feature set |
| Application | inference module that loads the saved pipelines; CLI or Streamlit app covering analysis results, model comparison, tuning results, ADR and IsCanceled prediction for a new booking, clustering view and selected-model information |
| Final evaluation | unlock the test set once, after all selection is finished |
| Engineering | one meaningful commit history per member; unit tests for the inference module |

---

## 8. Reproducibility

```
pip install -r requirements.txt
python main.py milestone1        # verify, analyze, baselines (regression, classification), K-Means, leakage audit
python main.py ablate            # preprocessing ablation (Section 5.2), about 3 minutes
python main.py report            # regenerate this report from outputs/
python tests/run_tests.py        # 19 tests
```
Environment: Python 3.12, scikit-learn 1.9, pandas 3.0, numpy 2.5, matplotlib 3.11, seaborn 0.13, scipy 1.18. Random seed 42 for every
stochastic step. Fitted artefacts are written to `artifacts/` and are not part of the ZIP.

## 9. Member contributions (fill in from the GitHub history before submitting)

| Member | Student ID | GitHub account | Contributions in this milestone |
|---|---|---|---|
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
