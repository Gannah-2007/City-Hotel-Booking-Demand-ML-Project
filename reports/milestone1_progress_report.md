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

|                        | value      |
|:-----------------------|:-----------|
| rows                   | 79330      |
| source_columns         | 31         |
| numeric_columns        | 18         |
| text_columns           | 13         |
| memory_MB              | 72.3       |
| first_arrival          | 2015-07-01 |
| last_arrival           | 2017-08-31 |
| schema_matches_H2_spec | True       |

Of the 31 columns, 18 are numeric and 13 are text (`Agent`, `Company` and the date column included, because of the padded strings) (the full inventory with ranges is in
`outputs/tables/variable_profile.csv`; numeric summary statistics in `summary_numeric.csv`).

### 2.2 Hidden missing values and padding

The file contains two traps that a plain `isna()` does not reveal: text columns are **space-padded** (so `'BB       '`
differs from `'BB'`) and missing values in `Agent` and `Company` are the **padded string `NULL`**, which pandas does not
convert to NaN.

| column           |   pandas_detects_missing |   NULL_strings_after_strip |   values_with_padding |
|:-----------------|-------------------------:|---------------------------:|----------------------:|
| Meal             |                        0 |                          0 |                 79330 |
| Country          |                       24 |                          0 |                     0 |
| ReservedRoomType |                        0 |                          0 |                 79330 |
| AssignedRoomType |                        0 |                          0 |                 79330 |
| DepositType      |                        0 |                          0 |                 79330 |
| Agent            |                        0 |                       8131 |                 79330 |
| Company          |                        0 |                      75641 |                 79330 |

After cleaning, the real missingness is:

|          |   missing_n |   missing_pct |
|:---------|------------:|--------------:|
| Children |           4 |          0.01 |
| Country  |          24 |          0.03 |
| Agent    |        8131 |         10.25 |
| Company  |       75641 |         95.35 |

![Missing values after cleaning (left) and category cardinality (right)](../outputs/figures/fig01_missing_cardinality.png)

*Missing values after cleaning (left) and category cardinality (right)*

Handling (all deterministic constants, not learned from data):

* `Agent` missing (10.2%) → level `NoAgent`: a missing agent means a direct booking, so it is information.
* `Company` is 95% missing → the identifier is dropped and replaced by the flag `HasCompany`.
* `Country` missing (24 rows) → level `Unknown`. `Children` missing (4 rows) → 0 (the mode, 96% of rows).
* High-cardinality columns (`Agent` 224 levels, `Country` 166) are one-hot encoded with **rare levels (fewer than 30 training
  rows) pooled** into one `infrequent` column. This pooling is fitted inside the pipeline on training rows only.

### 2.3 Duplicates

25,902 rows (32.7%) are exact duplicates across all 31 columns. They are much more common among cancelled bookings than
among stays, so removing them changes the base rate substantially (41.7% cancelled with duplicates, 30.0% without).

| IsCanceled   |   rows |   duplicate_rows |   duplicate_share |
|:-------------|-------:|-----------------:|------------------:|
| 0            | 46,228 |            8,849 |             0.191 |
| 1            | 33,102 |           17,053 |             0.515 |
| all          | 79,330 |           25,902 |             0.327 |

**Decision: drop exact duplicates.** There is no booking identifier, so we cannot prove that a duplicate is the same booking
entered twice rather than two genuine identical bookings (for example two rooms for one group). We drop them because
(a) otherwise a record and its twin can fall on opposite sides of a split and inflate scores (a random split on the data with duplicates gives AUC 0.923 versus 0.844 after de-duplication, Section 3.5), and (b) the large over-representation of
duplicates among cancellations (for example in the `Non Refund` deposit group, where about 93% of the rows are duplicates)
would otherwise distort the learned patterns. Because this choice changes the base rate, it is stated as a limitation and
can be switched off in `config.yaml` (`data.drop_exact_duplicates`).

The duplicates are not a random sample of bookings. Among arrivals before the test period they differ clearly from unique
bookings (long lead times with a second peak near 280 days, dominated by the `Groups` and `Offline TA/TO` segments, 47% `Non
Refund` deposits against 1.6%, and a cancellation rate of 66% against 29%):

|                           |   duplicate copy |   unique booking |
|:--------------------------|-----------------:|-----------------:|
| rows                      |        22011     |        42108     |
| share_of_rows_%           |           34.3   |           65.7   |
| cancel_rate               |            0.661 |            0.287 |
| mean_ADR                  |           89     |          104.4   |
| median_LeadTime           |          134     |           43     |
| mean_LeadTime             |          169.9   |           67.9   |
| mean_TotalNights          |            2.6   |            3.13  |
| share_NonRefund_deposit_% |           46.6   |            1.6   |
| share_repeated_guest_%    |            1.5   |            3.3   |

![Exact duplicates versus unique bookings (arrivals before the test period)](../outputs/figures/fig12_duplicates_profile.png)

*Exact duplicates versus unique bookings (arrivals before the test period)*

The sensitivity is measured in Section 3.5 (experiments I and J): keeping duplicates in both training and validation inflates
the chronological AUC from 0.822 to 0.888, while keeping them in training only leaves the honest validation AUC unchanged
(0.822), so dropping them costs nothing and removes the inflation.

### 2.4 Invalid and unusual values

|                                                    |   rows |
|:---------------------------------------------------|-------:|
| exact duplicates (31 source columns identical)     |  25902 |
| zero guests (adults+children+babies = 0)           |    167 |
| zero nights                                        |    331 |
| ADR == 0                                           |   1208 |
| ADR == 0 and not Complementary                     |    700 |
| ADR > 1000                                         |      1 |
| Babies >= 3                                        |      2 |
| MarketSegment / DistributionChannel == 'Undefined' |      4 |
| PreviousCancellations > 0 but not a repeated guest |   4647 |
| negative values in any numeric column              |      0 |
| unparsed arrival dates                             |      0 |
| ArrivalDateWeekNumber != ISO week of the date      |  42689 |

Decisions (rules defined without looking at the target, applied once to all data, logged in `row_filtering.csv`):

| Observation | Decision | Reason |
|---|---|---|
| Zero guests | drop (154 rows after de-duplication) | a booking for nobody is invalid |
| ADR = 5,400 (next largest 510) | drop (1 row) | entry error |
| Zero nights (every such row also has ADR = 0) | drop (231 rows) | 94% of them are `Check-Out` stays of zero nights, which is impossible; all have ADR 0 and only a 5.6% cancellation rate: administrative records that would also form a meaningless micro-cluster. The rule uses the night counts only, never the status |
| ADR = 0 outside the `Complementary` segment | drop **for the regression task only** (263 rows) | a missing price is not a real ADR label |
| `Undefined` segment / channel (4 rows) | keep, pooled as rare level | too few rows to matter |
| `ArrivalDateWeekNumber` disagrees with the ISO week of the date in about half of the rows | do not use; derive `ArrivalWeekOfYear` from the date | the column is not reproducible from the date |

| step                                                    |   rows_remaining |
|:--------------------------------------------------------|-----------------:|
| start                                                   |            79330 |
| drop exact duplicates (all 31 source columns identical) |            53428 |
| drop bookings with zero guests                          |            53274 |
| drop bookings with zero nights (administrative records) |            53043 |
| drop ADR > 1000 (entry error)                           |            53042 |

### 2.5 Distributions, skew and outliers

All modelling-related distributions below use the **training split only**.

![Distributions of the numeric modelling features (training split)](../outputs/figures/fig02_numeric_distributions.png)

*Distributions of the numeric modelling features (training split)*

![Share of rows per category (training split)](../outputs/figures/fig05_categorical_distributions.png)

*Share of rows per category (training split)*

Many count variables are zero-inflated (`Babies`, `Children`, `PreviousCancellationsAdj`, `DaysInWaitingList`): they are
almost always 0, which a log transform cannot fix; capping the extremes helps. Categorical columns are dominated by a few
levels (for example `Online TA`, `BB` meals, `Transient` customers).

|                                    |   skew_raw |   skew_after_log1p |   pct_outside_1.5IQR |   p99.9 |   max |
|:-----------------------------------|-----------:|-------------------:|---------------------:|--------:|------:|
| LeadTime                           |       1.6  |              -0.69 |                 3.87 |  447    | 626   |
| StaysInWeekendNights               |       1.08 |               0.16 |                 0.15 |    6    |  14   |
| StaysInWeekNights                  |       2.77 |              -0.25 |                 1.25 |   15    |  34   |
| Children                           |       3.55 |               3.2  |                 8.87 |    2    |   3   |
| Babies                             |      38.87 |              13.05 |                 0.77 |    1    |  10   |
| PreviousCancellationsAdj           |      25.4  |              14.58 |                 0.91 |    5    |  21   |
| PreviousBookingsNotCanceled        |      17.47 |               8.09 |                 2.86 |   29.97 |  58   |
| DaysInWaitingList                  |      14.39 |               7.82 |                 1.77 |  223    | 391   |
| TotalNights                        |       3.49 |               0.29 |                 2.12 |   21    |  48   |
| TotalGuests                        |       0.82 |              -0.09 |                36.93 |    5    |  12   |
| ADR                                |       0.64 |              -4.91 |                 4.06 |  278.88 | 451.5 |
| ADR (before removing the 5400 row) |      23.16 |                    |                      |         |       |

![Skewness before and after log1p (training split)](../outputs/figures/fig03_skew_log_transform.png)

*Skewness before and after log1p (training split)*

![Box plots and share of values beyond 1.5 IQR (training split)](../outputs/figures/fig04_outliers.png)

*Box plots and share of values beyond 1.5 IQR (training split)*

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

| MarketSegment   |   rows |   median |   Q1 |    Q3 |   IQR |   fence_1p5 |   fence_3p0 |   pct_above_1p5 |   n_above_3p0 |   max |   global_winsor_limit_p99.9 |
|:----------------|-------:|---------:|-----:|------:|------:|------------:|------------:|----------------:|--------------:|------:|----------------------------:|
| Online TA       | 20,534 |   108    | 89.2 | 134.1 |  44.8 |       201.4 |       268.6 |             2.1 |            24 | 375.5 |                         279 |
| Offline TA/TO   |  5,197 |    82    | 71.8 |  98.7 |  26.9 |       139   |       179.3 |             3.2 |            45 | 365   |                         279 |
| Direct          |  3,261 |   108    | 88   | 139.5 |  51.5 |       216.8 |       294   |             2.9 |             5 | 451.5 |                         279 |
| Groups          |  1,704 |    72    | 62   |  96   |  34   |       147   |       198   |             8.7 |             7 | 250   |                         279 |
| Corporate       |  1,632 |    75    | 65   |  95   |  30   |       140   |       185   |             3.3 |             4 | 220   |                         279 |
| Complementary   |    357 |     0    |  0   |   0   |   0   |         0   |         0   |             8.4 |            30 | 170   |                         279 |
| Aviation        |    119 |    95    | 95   | 110   |  15   |       132.5 |       155   |             0   |             0 | 110   |                         279 |
| ALL (global)    | 32,806 |    99.45 |      |       |       |             |             |                 |               | 451.5 |                         279 |

![ADR by market segment with the global winsorising limit (regression training rows)](../outputs/figures/fig17_adr_outliers_by_segment.png)

*ADR by market segment with the global winsorising limit (regression training rows)*

### 2.6 Relationship with the targets

![Cancellation rate per category (training split; dashed line = overall rate)](../outputs/figures/fig06_cancellation_by_category.png)

*Cancellation rate per category (training split; dashed line = overall rate)*

Cancellation rises steadily with lead time (11% for bookings made within a week, 40% at 6 to 12 months and 77% beyond one year, a small group), is higher
for `Online TA` and `Groups` than for `Corporate` and `Direct`, and differs strongly by country. Almost all `Non Refund`
bookings are cancelled (96% in the training split, from only 557 rows).

![ADR (regression target): distribution, seasonality, segment and room-type effects (training split)](../outputs/figures/fig07_adr_analysis.png)

*ADR (regression target): distribution, seasonality, segment and room-type effects (training split)*

ADR shows clear seasonality (summer peak), strong room-type and segment effects, and a level that drifts over time. This
non-stationarity is one reason for the chronological split, and a limitation for any model that must extrapolate.

|                             |   spearman_with_IsCanceled |
|:----------------------------|---------------------------:|
| LeadTime                    |                      0.202 |
| HasAgent                    |                      0.107 |
| TotalNights                 |                      0.086 |
| StaysInWeekNights           |                      0.086 |
| HasCompany                  |                     -0.084 |
| PreviousBookingsNotCanceled |                     -0.081 |
| ADR                         |                      0.073 |
| TotalGuests                 |                      0.072 |
| Adults                      |                      0.065 |
| IsRepeatedGuest             |                     -0.05  |
| StaysInWeekendNights        |                      0.045 |
| Children                    |                      0.036 |
| Babies                      |                     -0.018 |
| ArrivalWeekOfYear           |                      0.012 |
| PreviousCancellationsAdj    |                      0.01  |
| DaysInWaitingList           |                      0.008 |
| WeekendNightRatio           |                      0.003 |

![Spearman correlation of the booking-time numeric features and IsCanceled (training split)](../outputs/figures/fig08_correlation.png)

*Spearman correlation of the booking-time numeric features and IsCanceled (training split)*

`LeadTime` is the strongest monotone numeric signal (about 0.20). All numeric correlations are weak (|rho| ≤ 0.21), so much of the
predictive power must lie in the categorical variables and in interactions. Strongly correlated pairs are expected from
construction (`TotalGuests`/`Adults`, `TotalNights`/`StaysInWeekNights`) or from definition (`IsRepeatedGuest` /
`PreviousBookingsNotCanceled`):

| a                    | b                           |   spearman |
|:---------------------|:----------------------------|-----------:|
| StaysInWeekendNights | WeekendNightRatio           |       0.87 |
| IsRepeatedGuest      | PreviousBookingsNotCanceled |       0.87 |
| Adults               | TotalGuests                 |       0.86 |
| StaysInWeekNights    | TotalNights                 |       0.83 |
| HasCompany           | HasAgent                    |      -0.67 |

### 2.7 Extended analyses (training split, or train + validation for time views)

**Categorical association.** Cramér's V (bias-corrected; `Country` and `Agent` grouped to their top 15 levels) shows which
categoricals carry signal about cancellation (`Agent` 0.24, `DepositType` 0.20, `MarketSegment` 0.19, `Country` 0.18) and which
are redundant with each other (`MarketSegment`–`DistributionChannel` 0.75, `MarketSegment`–`Agent` 0.62). The redundancy is
harmless for trees but matters for linear models and for the PCA/LDA experiments.

|                     |   cramers_v_with_IsCanceled |
|:--------------------|----------------------------:|
| Agent               |                       0.242 |
| DepositType         |                       0.198 |
| MarketSegment       |                       0.186 |
| Country             |                       0.177 |
| DistributionChannel |                       0.128 |
| CustomerType        |                       0.109 |
| ReservedRoomType    |                       0.064 |
| ArrivalMonth        |                       0.064 |
| Meal                |                       0.053 |
| ArrivalDOW          |                       0.041 |

| a                   | b                   |   cramers_v |
|:--------------------|:--------------------|------------:|
| MarketSegment       | DistributionChannel |       0.746 |
| MarketSegment       | Agent               |       0.617 |
| DistributionChannel | Agent               |       0.526 |

![Cramér's V between the categorical features and IsCanceled (training split)](../outputs/figures/fig13_cramers_v.png)

*Cramér's V between the categorical features and IsCanceled (training split)*

**Mutual information and Spearman correlation** (against both targets) complement the linear correlations of Section 2.6.
Mutual information is inflated for high-cardinality columns (`Agent`, `Country`) and is used to rank, not to select.

![Mutual information with IsCanceled and ADR, and Spearman correlation with ADR (training split)](../outputs/figures/fig14_dependence_with_targets.png)

*Mutual information with IsCanceled and ADR, and Spearman correlation with ADR (training split)*

**Temporal trends.** Level shifts in the cancellation rate, ADR, lead time and the deposit mix over time are what a random
split would hide and what justifies the chronological protocol (test months are excluded from this figure).

![Monthly trends, train + validation](../outputs/figures/fig15_temporal_trends.png)

*Monthly trends, train + validation*

**Train → validation drift.** Population Stability Index and Kolmogorov–Smirnov statistics compare the validation months
(Jan–Apr 2017) with the **same calendar months of training** (Jan–Apr 2016): comparing against all of training would report
pure seasonality as drift (`ArrivalMonth` PSI above 6). The cancellation rate rises from 26.6% to 32.8%, and:

| feature                     | kind        |   psi_seasonal |   psi_all_train |   ks_stat | verdict        |
|:----------------------------|:------------|---------------:|----------------:|----------:|:---------------|
| Agent                       | categorical |          0.457 |           0.347 |           | major shift    |
| ADR                         | numeric     |          0.206 |           0.047 |    0.1994 | moderate shift |
| Country                     | categorical |          0.146 |           0.108 |           | moderate shift |
| CustomerType                | categorical |          0.136 |           0.227 |           | moderate shift |
| LeadTime                    | numeric     |          0.135 |           0.022 |    0.1204 | moderate shift |
| MarketSegment               | categorical |          0.076 |           0.061 |           | stable         |
| ReservedRoomType            | categorical |          0.057 |           0.034 |           | stable         |
| Meal                        | categorical |          0.032 |           0.038 |           | stable         |
| TotalNights                 | numeric     |          0.028 |           0.021 |    0.0708 | stable         |
| ArrivalMonth                | categorical |          0.024 |           6.522 |           | stable         |
| StaysInWeekNights           | numeric     |          0.02  |           0.015 |    0.0593 | stable         |
| TotalGuests                 | numeric     |          0.018 |           0.005 |    0.0418 | stable         |
| Adults                      | numeric     |          0.018 |           0.005 |    0.0433 | stable         |
| PreviousCancellationsAdj    | numeric     |          0.018 |           0.005 |    0.0056 | stable         |
| WeekendNightRatio           | numeric     |          0.017 |           0.013 |    0.0476 | stable         |
| ArrivalDOW                  | categorical |          0.015 |           0.004 |           | stable         |
| DistributionChannel         | categorical |          0.014 |           0.013 |           | stable         |
| StaysInWeekendNights        | numeric     |          0.012 |           0.004 |    0.0476 | stable         |
| HasAgent                    | numeric     |          0.004 |           0.002 |    0.0208 | stable         |
| HasCompany                  | numeric     |          0.003 |           0.002 |    0.0126 | stable         |
| Children                    | numeric     |          0.002 |           0     |    0.0097 | stable         |
| IsRepeatedGuest             | numeric     |          0.001 |           0     |    0.0067 | stable         |
| DepositType                 | categorical |          0.001 |           0.001 |           | stable         |
| Babies                      | numeric     |          0     |           0     |    0.001  | stable         |
| DaysInWaitingList           | numeric     |          0     |           0     |    0.0173 | stable         |
| PreviousBookingsNotCanceled | numeric     |          0     |           0     |    0.008  | stable         |

|             |   train (all) |   train (same calendar months) |   validation |
|:------------|--------------:|-------------------------------:|-------------:|
| cancel_rate |         0.278 |                          0.266 |        0.328 |
| mean_ADR    |       105.028 |                         92.102 |      105.416 |

![Seasonally matched PSI per feature (validation only)](../outputs/figures/fig18_drift_train_vs_val.png)

*Seasonally matched PSI per feature (validation only)*

Consequences: (1) `Agent` has a major shift (PSI 0.46), which is why target-encoding it did not help (Section 5.2);
(2) same-month ADR rose from 92.1 to 105.4, a price-level trend that tree models cannot extrapolate, which is why a year
feature helps the regression (Section 5.2); (3) `LeadTime`, `Country` and `CustomerType` show moderate drift and should be
watched when the final test set is evaluated.

**PCA preview** (Milestone 2 groundwork, fitted on training rows of the scaled matrix): 14 components explain 80% of the
variance, 26 explain 90%, 39 explain 95% and 74 explain 99% of the 162-column matrix. The slow decay confirms that the one-hot
representation is high-dimensional with weakly correlated columns, so PCA is expected to help distance-based models more than trees.

|                |   components_needed |
|:---------------|--------------------:|
| 80%            |                  14 |
| 90%            |                  26 |
| 95%            |                  39 |
| 99%            |                  74 |
| matrix_columns |                 162 |

![Scree plot and cumulative explained variance (training split)](../outputs/figures/fig16_pca_preview.png)

*Scree plot and cumulative explained variance (training split)*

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

| column                   | risk      | classification   | regression   | clustering   | reason                                                                                                                                                                                                                                                                                                                  |
|:-------------------------|:----------|:-----------------|:-------------|:-------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ReservationStatus        | direct    | exclude          | exclude      | exclude      | Final status (Check-Out / Canceled / No-Show) is a deterministic function of IsCanceled and only exists after the outcome.                                                                                                                                                                                              |
| ReservationStatusDate    | direct    | exclude          | exclude      | exclude      | Date of the last status change: the cancellation date for cancelled bookings, the departure date otherwise. It encodes the outcome and the future.                                                                                                                                                                      |
| IsCanceled               | direct    | target           | exclude      | exclude      | An eventual outcome. Unknown at booking time, so it cannot predict ADR and cannot define clusters.                                                                                                                                                                                                                      |
| AssignedRoomType         | indirect  | exclude          | exclude      | exclude      | Assigned at check-in: cancelled bookings keep the reserved room while room changes happen almost only for stays (1.3% of cancelled vs 14.7% of stays; cancellation rate 45% when rooms match, 6% when they differ). For ADR it also reflects upgrades decided after booking.                                            |
| RequiredCarParkingSpaces | indirect  | exclude          | exclude      | exclude      | Zero for every cancelled booking: a post-stay variable.                                                                                                                                                                                                                                                                 |
| BookingChanges           | temporal  | exclude          | exclude      | exclude      | Amendments accumulate between booking and check-in/cancellation, so the final count is not known at the prediction point; amendments also change the final ADR.                                                                                                                                                         |
| TotalOfSpecialRequests   | temporal  | exclude          | exclude      | exclude      | Requests accumulate after booking and are far fewer for cancelled bookings.                                                                                                                                                                                                                                             |
| PreviousCancellations    | indirect  | replaced         | replaced     | replaced     | Contaminated by the outcome: for guests flagged as not repeated (logically impossible to have a history) it equals >0 and the booking is cancelled 99.9% of the time (686 train rows, none in validation, concentrated in 2015). Replaced by PreviousCancellationsAdj, which keeps the history of repeated guests only. |
| ArrivalDateWeekNumber    | quality   | exclude          | exclude      | exclude      | Disagrees with the ISO week of the arrival date in about half the rows; month, weekday and ISO week are derived from the date instead.                                                                                                                                                                                  |
| Company                  | quality   | replaced         | replaced     | exclude      | 95% missing identifier; replaced by the HasCompany flag.                                                                                                                                                                                                                                                                |
| ADR                      | monitored | use              | target       | use          | ADR is derived from total lodging revenue / nights, so it can include later amendments. Accepted as a booking-time price signal for classification/clustering and monitored by the audit experiments.                                                                                                                   |
| DaysInWaitingList        | monitored | use              | use          | exclude      | Known when the booking is confirmed (still before the stay). Borderline: kept, re-examined in the audit.                                                                                                                                                                                                                |
| DepositType              | monitored | use              | use          | exclude      | A booking-time term, so valid for prediction. Excluded from clustering because 'Non Refund' is a near-proxy for cancellation and would make the segments depend on the outcome.                                                                                                                                         |
| Country                  | none      | use              | use          | exclude      | High cardinality (166 levels); would dominate a distance-based clustering.                                                                                                                                                                                                                                              |
| Agent                    | none      | use              | use          | exclude      | High cardinality identifier (224 levels); not meaningful in a distance metric.                                                                                                                                                                                                                                          |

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

![Evidence for the leakage-prone columns (all rows; structural evidence only)](../outputs/figures/fig10_leakage_evidence.png)

*Evidence for the leakage-prone columns (all rows; structural evidence only)*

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

|                                           |   rows |   cancel_rate |
|:------------------------------------------|-------:|--------------:|
| PrevCancel = 0                            |  40689 |         0.277 |
| PrevCancel > 0, NOT repeated (impossible) |    686 |         0.999 |
| PrevCancel > 0, repeated guest            |    379 |         0.282 |

|            |   inconsistent_rows |   cancel_rate_of_those |
|:-----------|--------------------:|-----------------------:|
| train      |                 686 |                  0.999 |
| validation |                   0 |                        |

![Cancellation rate by history group (train + validation rows)](../outputs/figures/fig11_previous_cancellations.png)

*Cancellation rate by history group (train + validation rows)*

The artefact is entirely inside the training period (none in validation), so it does not change the validation score
(AUC 0.822 with the raw counter and 0.822 with the repaired one), which is exactly why a validation score alone would
never reveal it. It does matter in two places: cross-validation inside the training set, and the clustering, where the first
version of K-Means built an entire 761-booking "cluster" (98% cancelled) out of this artefact. **Repair rule:**
`PreviousCancellationsAdj = PreviousCancellations` only when `IsRepeatedGuest = 1`, otherwise 0. The rule uses booking-time
columns only. The raw counter is excluded from every task.

### 3.5 Preliminary audit results

Automated checks (`python main.py audit`, all passing):

| task           | check                                                                           | result   | detail                                                                                                                                                                                |
|:---------------|:--------------------------------------------------------------------------------|:---------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| all            | Every one of the 31 source columns has an explicit decision                     | PASS     | unaccounted: none                                                                                                                                                                     |
| classification | No excluded / target / leaky column is used as a feature                        | PASS     | 26 features; banned set size 8                                                                                                                                                        |
| classification | Target is never an input feature                                                | PASS     | target = IsCanceled                                                                                                                                                                   |
| regression     | No excluded / target / leaky column is used as a feature                        | PASS     | 24 features; banned set size 9                                                                                                                                                        |
| regression     | Target is never an input feature                                                | PASS     | target = ADR                                                                                                                                                                          |
| clustering     | No excluded / target / leaky column is used as a feature                        | PASS     | 10 features; banned set size 13                                                                                                                                                       |
| clustering     | Target is never an input feature                                                | PASS     | target = None                                                                                                                                                                         |
| classification | train < validation < test chronologically                                       | PASS     | 2016-12-31 < 2017-01-01, 2017-04-30 < 2017-05-01                                                                                                                                      |
| classification | No row shared between train / validation / test                                 | PASS     | index sets disjoint                                                                                                                                                                   |
| classification | No exact duplicate record anywhere                                              | PASS     | checked on the 31 source columns                                                                                                                                                      |
| classification | Final test set is locked in Milestone 1                                         | PASS     | accessing .test raises PermissionError                                                                                                                                                |
| regression     | train < validation < test chronologically                                       | PASS     | 2016-12-31 < 2017-01-01, 2017-04-30 < 2017-05-01                                                                                                                                      |
| regression     | No row shared between train / validation / test                                 | PASS     | index sets disjoint                                                                                                                                                                   |
| regression     | No exact duplicate record anywhere                                              | PASS     | checked on the 31 source columns                                                                                                                                                      |
| regression     | Final test set is locked in Milestone 1                                         | PASS     | accessing .test raises PermissionError                                                                                                                                                |
| classification | PreviousCancellationsAdj > 0 only for repeated guests                           | PASS     | 0 inconsistent rows left in train+val                                                                                                                                                 |
| regression     | PreviousCancellationsAdj > 0 only for repeated guests                           | PASS     | 0 inconsistent rows left in train+val                                                                                                                                                 |
| classification | Winsorising limits equal TRAIN-only quantiles                                   | PASS     | 4 of 10 limits would differ if fitted on all data                                                                                                                                     |
| classification | Scaler mean equals TRAIN mean (Adults)                                          | PASS     | scaler 1.8554, train 1.8554, all rows 1.8827                                                                                                                                          |
| classification | Category levels are those seen in TRAIN (rare ones pooled)                      | PASS     | Agent: 184 levels learned from train (184 present), 136 pooled as 'infrequent'                                                                                                        |
| classification | Target-encoder statistics come from TRAIN only (target_mean_ == train mean)     | PASS     | encoder mean 0.2783, train 0.2783, validation 0.3279                                                                                                                                  |
| classification | Unseen Country / Agent level falls back to the training mean (no crash, no NaN) | PASS     | ok                                                                                                                                                                                    |
| clustering     | Clustering pipeline never contains a supervised (target) encoder                | PASS     | te_cols are ignored for task='clustering'                                                                                                                                             |
| classification | Shuffled-label test: validation AUC about 0.5                                   | PASS     | AUC = 0.504                                                                                                                                                                           |
| regression     | Shuffled-label test: validation R2 about 0 (or below)                           | PASS     | R2 = -0.014                                                                                                                                                                           |
| classification | No kept feature is a near-perfect predictor on its own                          | PASS     | best kept single-feature AUC = 0.670                                                                                                                                                  |
| regression     | No kept feature is a near-perfect predictor on its own                          | PASS     | best kept single-feature R2 = 0.387                                                                                                                                                   |
| clustering     | No outcome / status / post-booking column is used to form clusters              | PASS     | features: ['LeadTime', 'TotalNights', 'TotalGuests', 'ADR', 'PreviousCancellationsAdj', 'PreviousBookingsNotCanceled', 'IsRepeatedGuest', 'HasKids', 'MarketSegment', 'CustomerType'] |
| clustering     | Contaminated PreviousCancellations is not a clustering feature                  | PASS     | the repaired PreviousCancellationsAdj is used instead                                                                                                                                 |
| clustering     | DepositType (near-proxy for cancellation) is not a clustering feature           | PASS     | excluded; re-test as a sensitivity run in Milestone 2                                                                                                                                 |

Single-feature scan (a tiny model per column, scored on validation): it catches only the **direct** leaks.

| feature                     | kind     |   single_feature_AUC |
|:----------------------------|:---------|---------------------:|
| ReservationStatus           | EXCLUDED |                1     |
| StatusDaysFromArrival       | EXCLUDED |                1     |
| Agent                       | kept     |                0.67  |
| LeadTime                    | kept     |                0.649 |
| MarketSegment               | kept     |                0.614 |
| Country                     | kept     |                0.589 |
| ADR                         | kept     |                0.583 |
| TotalOfSpecialRequests      | EXCLUDED |                0.582 |
| DistributionChannel         | kept     |                0.571 |
| TotalNights                 | kept     |                0.567 |
| TotalGuests                 | kept     |                0.561 |
| Adults                      | kept     |                0.559 |
| BookingChanges              | EXCLUDED |                0.557 |
| StaysInWeekNights           | kept     |                0.553 |
| RoomMismatch                | EXCLUDED |                0.551 |
| WeekendNightRatio           | kept     |                0.548 |
| HasAgent                    | kept     |                0.542 |
| ArrivalDOW                  | kept     |                0.54  |
| StaysInWeekendNights        | kept     |                0.537 |
| CustomerType                | kept     |                0.531 |
| ReservedRoomType            | kept     |                0.53  |
| ArrivalMonth                | kept     |                0.525 |
| HasCompany                  | kept     |                0.523 |
| RequiredCarParkingSpaces    | EXCLUDED |                0.522 |
| DepositType                 | kept     |                0.522 |
| PreviousBookingsNotCanceled | kept     |                0.52  |
| IsRepeatedGuest             | kept     |                0.519 |
| Meal                        | kept     |                0.517 |
| Children                    | kept     |                0.514 |
| AssignedRoomType            | EXCLUDED |                0.511 |
| Babies                      | kept     |                0.503 |
| DaysInWaitingList           | kept     |                0.501 |
| PreviousCancellationsAdj    | kept     |                0.499 |

Incremental experiments, validation ROC-AUC for classification (the same gradient-boosting model, one group of suspicious
columns added at a time, plus split-protocol experiments with clean features):

|                                                                             |   AUC |
|:----------------------------------------------------------------------------|------:|
| A clean booking-time features (used)                                        | 0.822 |
| B + BookingChanges, TotalOfSpecialRequests                                  | 0.85  |
| C + RoomMismatch, RequiredCarParkingSpaces                                  | 0.863 |
| D + StatusDaysFromArrival (ReservationStatusDate)                           | 1     |
| E + ReservationStatus                                                       | 1     |
| H1 raw (contaminated) PreviousCancellations instead of the repaired feature | 0.822 |
| H2 all customer-history features dropped                                    | 0.82  |
| F random 80/20 hold-out, duplicates kept                                    | 0.923 |
| G random 80/20 hold-out, deduplicated                                       | 0.844 |
| I temporal hold-out, duplicates kept in train AND validation                | 0.888 |
| J duplicates kept in train only, scored on the deduplicated validation set  | 0.822 |

For **regression** the same experiment shows no measurable gain from any suspicious column (R² stays between 0.683 and 0.685):

|                                                    |    R2 |    MAE |
|:---------------------------------------------------|------:|-------:|
| A clean booking-time features (used)               | 0.685 | 15.046 |
| B + AssignedRoomType                               | 0.685 | 15.002 |
| C + BookingChanges, SpecialRequests, ParkingSpaces | 0.683 | 15.123 |
| D + IsCanceled (outcome)                           | 0.685 | 15.049 |
| E + all of the above + ReservationStatus           | 0.685 | 15.037 |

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

|                          |   AUC |
|:-------------------------|------:|
| strict (24 features)     | 0.82  |
| default (26 features)    | 0.822 |
| borderline (27 features) | 0.843 |
| extended (29 features)   | 0.82  |

|                          |    R2 |    MAE |
|:-------------------------|------:|-------:|
| strict (23 features)     | 0.684 | 15.091 |
| default (24 features)    | 0.685 | 15.046 |
| borderline (25 features) | 0.688 | 14.966 |
| extended (29 features)   | 0.689 | 14.843 |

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

|               |   rows | first      | last       | cancel_rate   | mean_ADR   |
|:--------------|-------:|:-----------|:-----------|:--------------|:-----------|
| train         |  33028 | 2015-07-01 | 2016-12-31 | 0.278         | 105.03     |
| val           |   8726 | 2017-01-01 | 2017-04-30 | 0.328         | 105.42     |
| test (locked) |  11288 | 2017-05-01 | 2017-08-31 | locked        | locked     |

![Temporal split by arrival date (cancellation rate shown for train + validation only)](../outputs/figures/fig09_time_split.png)

*Temporal split by arrival date (cancellation rate shown for train + validation only)*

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

| model_family               | models                                                      | scaled_pipeline   | numeric_treatment                                                          | categorical_treatment                                                                                       | rationale                                                                                                     |
|:---------------------------|:------------------------------------------------------------|:------------------|:---------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|
| tree / boosting            | Decision Tree, Random Forest, XGBoost, HistGradientBoosting | False             | median impute only                                                         | one-hot (levels with < min_category_frequency pooled); target encoding only where the ablation justified it | splits are invariant to monotone transforms and scale; clipping/log would only discard information            |
| linear                     | Linear / Logistic Regression                                | True              | median impute -> winsorise p99.9 (+ log1p on skewed counts) -> standardise | one-hot (+ target encoding only where justified)                                                            | coefficients and regularisation depend on scale; skew and the ADR tail distort fits                           |
| distance / kernel / neural | KNN, SVM (RBF), MLP                                         | True              | same as linear                                                             | same as linear                                                                                              | distances, kernels and gradient steps are dominated by the largest-scale feature without standardisation      |
| probabilistic              | Gaussian Naive Bayes                                        | True              | same as linear (log1p makes count features closer to Gaussian)             | same as linear                                                                                              | per-feature Gaussian likelihood is a poor fit for raw heavy-tailed counts                                     |
| clustering                 | K-Means, Agglomerative, DBSCAN, GMM                         | True              | same as linear (fitted on all cleaned rows: unsupervised, no label)        | one-hot only; NEVER target-encoded                                                                          | Euclidean proximity requires comparable scales; a supervised encoder would feed the outcome into the segments |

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

| variant                                                           | target_encoded   |   tree_cv_AUC |   tree_val_AUC |   linear_cv_AUC |   linear_val_AUC |
|:------------------------------------------------------------------|:-----------------|--------------:|---------------:|----------------:|-----------------:|
| A  original set (one-hot Country/Agent, ArrivalMonth categorical) | -                |         0.738 |          0.823 |           0.728 |            0.798 |
| B  + target-encode Country and Agent                              | Country,Agent    |         0.734 |          0.818 |           0.713 |            0.779 |
| C  + target-encode Agent only                                     | Agent            |         0.74  |          0.824 |           0.718 |            0.793 |
| D  + target-encode Country only                                   | Country          |         0.737 |          0.82  |           0.724 |            0.783 |
| E  ArrivalMonth categorical -> MonthSin/MonthCos                  | -                |         0.736 |          0.823 |           0.73  |            0.799 |
| F  + HasAgent, WeekendNightRatio                                  | -                |         0.739 |          0.823 |           0.728 |            0.798 |
| G  + WeekSin/WeekCos (cyclical ISO week)                          | -                |         0.739 |          0.823 |           0.727 |            0.798 |
| H  everything new (E+F+G), one-hot Country/Agent                  | -                |         0.738 |          0.822 |           0.73  |            0.799 |

Regression (R², MAE on validation):

| variant                                                                                                | target_encoded   |   tree_cv_R2 |   tree_val_R2 |   tree_val_MAE |   linear_cv_R2 |   linear_val_R2 |   linear_val_MAE |
|:-------------------------------------------------------------------------------------------------------|:-----------------|-------------:|--------------:|---------------:|---------------:|----------------:|-----------------:|
| A  original set (one-hot Country/Agent, ArrivalMonth categorical)                                      | -                |        0.423 |         0.683 |         14.967 |          0.334 |           0.664 |           15.573 |
| B  + target-encode Country and Agent                                                                   | Country,Agent    |        0.426 |         0.687 |         14.998 |          0.331 |           0.656 |           15.78  |
| C  + target-encode Agent only                                                                          | Agent            |        0.441 |         0.688 |         15.01  |          0.33  |           0.656 |           15.792 |
| D  + target-encode Country only                                                                        | Country          |        0.42  |         0.681 |         14.992 |          0.334 |           0.664 |           15.569 |
| E  ArrivalMonth categorical -> MonthSin/MonthCos                                                       | -                |        0.351 |         0.684 |         14.958 |          0.078 |           0.652 |           15.697 |
| F  + HasAgent, WeekendNightRatio                                                                       | -                |        0.42  |         0.684 |         14.931 |          0.333 |           0.664 |           15.577 |
| G  + WeekSin/WeekCos (cyclical ISO week)                                                               | -                |        0.37  |         0.685 |         14.925 |          0.325 |           0.666 |           15.551 |
| H  drop ArrivalWeekOfYear (redundant with month, poor linear numeric)                                  | -                |        0.453 |         0.69  |         14.893 |          0.4   |           0.664 |           15.531 |
| I  H + target-encode Agent only                                                                        | Agent            |        0.449 |         0.7   |         14.686 |          0.385 |           0.656 |           15.781 |
| J  H + target-encode Country and Agent                                                                 | Country,Agent    |        0.45  |         0.698 |         14.78  |          0.388 |           0.656 |           15.771 |
| K  H + ArrivalDateYear (booking-time price-level trend; validation is a year no training row has seen) | -                |        0.465 |         0.688 |         14.952 |          0.406 |           0.723 |           14.205 |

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

| model                  |   cv_MAE_mean |   cv_MAE_std |   cv_RMSE_mean |   cv_R2_mean |   val_MAE |   val_MSE |   val_RMSE |   val_R2 |   fit_time_s |
|:-----------------------|--------------:|-------------:|---------------:|-------------:|----------:|----------:|-----------:|---------:|-------------:|
| dummy_mean             |        28.863 |        4.38  |         38.918 |       -0.227 |    27.489 |  1398.3   |     37.394 |   -0     |        0.271 |
| linear_regression      |        20.521 |        4.869 |         26.568 |        0.404 |    14.202 |   386.78  |     19.667 |    0.723 |        0.711 |
| decision_tree          |        23.792 |        3.332 |         32.277 |        0.16  |    18.308 |   709.255 |     26.632 |    0.493 |        0.775 |
| hist_gradient_boosting |        19.304 |        4.569 |         25.498 |        0.465 |    14.952 |   436.166 |     20.885 |    0.688 |        4.296 |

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

| model                  |   cv_ROC_AUC_mean |   cv_ROC_AUC_std |   cv_F1_mean |   val_Accuracy |   val_Precision |   val_Recall |   val_F1 |   val_ROC_AUC |   val_PR_AUC |   fit_time_s |
|:-----------------------|------------------:|-----------------:|-------------:|---------------:|----------------:|-------------:|---------:|--------------:|-------------:|-------------:|
| dummy_prior            |             0.5   |            0     |        0     |          0.672 |           0     |        0     |    0     |         0.5   |        0.328 |        0.274 |
| gaussian_nb            |             0.633 |            0.061 |        0.47  |          0.62  |           0.453 |        0.766 |    0.569 |         0.703 |        0.516 |        0.385 |
| logistic_regression    |             0.728 |            0.049 |        0.337 |          0.733 |           0.649 |        0.403 |    0.497 |         0.798 |        0.635 |        0.894 |
| decision_tree          |             0.592 |            0.041 |        0.389 |          0.688 |           0.525 |        0.499 |    0.512 |         0.64  |        0.427 |        0.677 |
| hist_gradient_boosting |             0.739 |            0.074 |        0.373 |          0.742 |           0.645 |        0.476 |    0.548 |         0.823 |        0.676 |        4.165 |

Validation confusion matrices (rows = actual, columns = predicted, threshold 0.5):

Gradient boosting:

|          |   pred_0 |   pred_1 |
|:---------|---------:|---------:|
| actual_0 |     5114 |      751 |
| actual_1 |     1498 |     1363 |

Logistic regression:

|          |   pred_0 |   pred_1 |
|:---------|---------:|---------:|
| actual_0 |     5242 |      623 |
| actual_1 |     1708 |     1153 |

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

| algorithm   | config                    |   n_clusters |   silhouette |   davies_bouldin |   calinski_harabasz |   n_rows |   n_matrix_columns |   fit_time_s |
|:------------|:--------------------------|-------------:|-------------:|-----------------:|--------------------:|---------:|-------------------:|-------------:|
| kmeans      | baseline (k=8, n_init=10) |            8 |        0.198 |            1.336 |             14167.8 |    53042 |                 20 |         0.58 |

Preliminary investigation of the number of clusters (internal criteria only; no label is used):

|   k |   inertia |   silhouette |   davies_bouldin |   calinski_harabasz |
|----:|----------:|-------------:|-----------------:|--------------------:|
|   2 |    356221 |        0.686 |            0.899 |             16611.9 |
|   3 |    284211 |        0.428 |            0.962 |             17129.4 |
|   4 |    240842 |        0.266 |            1.314 |             16659.2 |
|   5 |    207886 |        0.272 |            1.209 |             16576.9 |
|   6 |    187265 |        0.198 |            1.286 |             15889.6 |
|   7 |    173570 |        0.194 |            1.342 |             14983.2 |
|   8 |    162991 |        0.198 |            1.336 |             14167.8 |
|   9 |    154461 |        0.192 |            1.316 |             13447.2 |
|  10 |    147871 |        0.192 |            1.351 |             12748.2 |

![Elbow, silhouette and Davies–Bouldin versus the number of clusters](../outputs/figures/cluster_k_selection.png)

*Elbow, silhouette and Davies–Bouldin versus the number of clusters*

The silhouette is highest at k = 2 (0.69) and k = 3 (0.43) and then settles near 0.2 to 0.3, with a local optimum at k = 5
(0.272) among k ≥ 4. The very high value at k = 2 probably reflects a small, extreme group rather than meaningful
segments: the PCA view below shows the two repeated-guest clusters (2 and 5) on an isolated arm far from a dense,
overlapping main body, so a two-cluster solution can score well simply by separating them from everything else. This will be
verified in Milestone 2 before any k is chosen. The baseline k = 8 is deliberately not
tuned here.

![K-Means baseline (k = 8) in the first two principal components (10,000-row sample)](../outputs/figures/cluster_pca_baseline.png)

*K-Means baseline (k = 8) in the first two principal components (10,000-row sample)*

Cluster profile in original units (the last column is shown post hoc for interpretation only):

|   cluster |   size |   share_% |   mean_LeadTime |   mean_TotalNights |   mean_TotalGuests |   mean_ADR |   mean_PreviousCancellationsAdj |   mean_PreviousBookingsNotCanceled |   mean_IsRepeatedGuest |   mean_HasKids | top_MarketSegment   | top_CustomerType   |   posthoc_cancel_rate |
|----------:|-------:|----------:|----------------:|-------------------:|-------------------:|-----------:|--------------------------------:|-----------------------------------:|-----------------------:|---------------:|:--------------------|:-------------------|----------------------:|
|         0 |   8289 |      15.6 |           65.66 |               3.08 |               2.4  |     159.9  |                            0    |                               0    |                   0    |           0    | Online TA (89%)     | Transient (95%)    |                 0.375 |
|         1 |   9661 |      18.2 |          111.27 |               2.13 |               2.04 |      92.93 |                            0    |                               0.01 |                   0    |           0    | Online TA (47%)     | Transient (68%)    |                 0.312 |
|         2 |   1163 |       2.2 |           12.98 |               1.84 |               1.31 |      74.26 |                            0.08 |                               3.64 |                   0.99 |           0.03 | Corporate (53%)     | Transient (86%)    |                 0.121 |
|         3 |   5163 |       9.7 |           85.22 |               3.36 |               3.31 |     151.46 |                            0    |                               0    |                   0    |           1    | Online TA (77%)     | Transient (91%)    |                 0.339 |
|         4 |  15277 |      28.8 |          102.31 |               4.77 |               2.02 |      98.91 |                            0    |                               0    |                   0    |           0    | Online TA (81%)     | Transient (92%)    |                 0.358 |
|         5 |    392 |       0.7 |           14.51 |               1.75 |               1.16 |      62.77 |                            2.8  |                              14.81 |                   1    |           0.01 | Corporate (71%)     | Transient (92%)    |                 0.122 |
|         6 |   7090 |      13.4 |            3.24 |               1.63 |               1.65 |     103.53 |                            0    |                               0    |                   0    |           0    | Online TA (54%)     | Transient (87%)    |                 0.117 |
|         7 |   6007 |      11.3 |           78.82 |               2.78 |               1    |      93.44 |                            0    |                               0.01 |                   0    |           0    | Online TA (43%)     | Transient (59%)    |                 0.277 |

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

| period         | model                  |   bookings |   cancel_rate |   AUC |   AUC_LeadTime_only |   Recall@0.5 |   Brier |   baseline_Brier (month rate in train) |   Brier_skill_vs_baseline |
|:---------------|:-----------------------|-----------:|--------------:|------:|--------------------:|-------------:|--------:|---------------------------------------:|--------------------------:|
| ALL validation | logistic_regression    |       8726 |         0.328 | 0.798 |               0.66  |        0.403 |   0.169 |                                  0.225 |                     0.249 |
| ALL validation | hist_gradient_boosting |       8726 |         0.328 | 0.823 |               0.66  |        0.476 |   0.157 |                                  0.225 |                     0.3   |
| 2017-01        | logistic_regression    |       1685 |         0.326 | 0.824 |               0.723 |        0.443 |   0.158 |                                  0.234 |                     0.323 |
| 2017-01        | hist_gradient_boosting |       1685 |         0.326 | 0.851 |               0.723 |        0.546 |   0.145 |                                  0.234 |                     0.379 |
| 2017-02        | logistic_regression    |       1921 |         0.31  | 0.797 |               0.7   |        0.31  |   0.167 |                                  0.221 |                     0.243 |
| 2017-02        | hist_gradient_boosting |       1921 |         0.31  | 0.828 |               0.7   |        0.366 |   0.155 |                                  0.221 |                     0.299 |
| 2017-03        | logistic_regression    |       2460 |         0.291 | 0.781 |               0.629 |        0.378 |   0.167 |                                  0.207 |                     0.195 |
| 2017-03        | hist_gradient_boosting |       2460 |         0.291 | 0.808 |               0.629 |        0.435 |   0.155 |                                  0.207 |                     0.249 |
| 2017-04        | logistic_regression    |       2660 |         0.376 | 0.793 |               0.623 |        0.454 |   0.178 |                                  0.239 |                     0.252 |
| 2017-04        | hist_gradient_boosting |       2660 |         0.376 | 0.812 |               0.623 |        0.534 |   0.169 |                                  0.239 |                     0.293 |

| period         | model                  |   bookings |   mean_ADR |    MAE |   RMSE |    R2 |   baseline_MAE (same month in train) |   MAE_skill_vs_baseline |
|:---------------|:-----------------------|-----------:|-----------:|-------:|-------:|------:|-------------------------------------:|------------------------:|
| ALL validation | linear_regression      |       8707 |    105.646 | 14.202 | 19.667 | 0.723 |                               25.082 |                   0.434 |
| ALL validation | hist_gradient_boosting |       8707 |    105.646 | 14.952 | 20.885 | 0.688 |                               25.082 |                   0.404 |
| 2017-01        | linear_regression      |       1681 |     91.747 | 13.418 | 17.533 | 0.581 |                               21.53  |                   0.377 |
| 2017-01        | hist_gradient_boosting |       1681 |     91.747 | 10.199 | 13.911 | 0.736 |                               21.53  |                   0.526 |
| 2017-02        | linear_regression      |       1912 |     95.987 | 12.972 | 17.268 | 0.71  |                               22.234 |                   0.417 |
| 2017-02        | hist_gradient_boosting |       1912 |     95.987 | 10.73  | 14.679 | 0.791 |                               22.234 |                   0.517 |
| 2017-03        | linear_regression      |       2459 |     96.618 | 16.994 | 22.024 | 0.501 |                               20.925 |                   0.188 |
| 2017-03        | hist_gradient_boosting |       2459 |     96.618 | 11.412 | 17.896 | 0.671 |                               20.925 |                   0.455 |
| 2017-04        | linear_regression      |       2655 |    129.763 | 13     | 20.244 | 0.749 |                               33.23  |                   0.609 |
| 2017-04        | hist_gradient_boosting |       2655 |    129.763 | 24.279 | 29.259 | 0.476 |                               33.23  |                   0.269 |

![Validation performance per month and against the seasonal baselines](../outputs/figures/fig19_validation_by_month.png)

*Validation performance per month and against the seasonal baselines*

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
