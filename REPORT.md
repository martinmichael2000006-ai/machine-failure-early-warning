# Machine Failure Early Warning - Machine Learning Project Report

Dataset: AI4I 2020 Predictive Maintenance (UCI) · Task: binary classification · Final model: Random Forest + alert threshold · App: Streamlit
(All numbers below come from `reports/results.md` and `reports/eda_findings.md`; figures are in `reports/figures/`.)

## 1. Problem definition and data understanding

**Problem.** Unplanned machine stops are expensive. Operators and maintenance planners need an early, explainable warning that a machine is about to fail, based on readings they already have: product quality type, air and process temperature, rotational speed, torque and tool wear.

**Why ML.** Failures do not come from one sensor crossing one limit. They come from combinations (high torque with high wear, low temperature difference at low speed, power outside a band). A single-threshold alarm misses these combinations; a model can learn them and say which inputs drove the warning.

**Task and output.** Binary classification, target `Machine failure` (1 = failure). The application returns a risk score, an alert / no-alert decision and a per-prediction explanation.

**Measurable success criteria (set before reading test results).** On the untouched test set: PR-AUC >= 0.85, recall >= 0.80 and precision >= 0.80 at the chosen alert threshold, and every prediction accompanied by an explanation.

**Dataset.** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (S. Matzka, 2020; licence as stated on the UCI page, CC BY 4.0). 10,000 rows and 14 columns, collected by simulation of milling-machine behaviour (synthetic, not real plant logs). Limits: synthetic generator with simplified rules, no time ordering, only 339 failures.

**Inspection.** Shape (10000, 14); `Type` is the only categorical input (L 60%, M 30%, H 10%); 5 numeric inputs; no missing cells. Speed is right-skewed (skew 1.99, kurtosis 7.39); the other inputs are roughly symmetric.

**Target balance.** 3.39% failures (339 of 10,000). Test and train keep this share (train 271, test 68 failures).

**Leakage and identifiers.**
- `TWF, HDF, PWF, OSF, RNF` are the five failure modes; `Machine failure` is their union, so they would leak the answer. Removed from inputs and used only for error analysis.
- `UDI` and `Product ID` are identifiers (the first letter of `Product ID` repeats `Type`). Removed.

**Who benefits / how it is used.** An operator enters (or a system feeds) the current reading, sees the alert and the reasons, and a technician decides whether to inspect. It is decision support, not an automatic shutdown.

## 2. Data cleaning

| check | before | after |
|---|---|---|
| missing cells (features + target) | 0 | 0 |
| duplicate rows (features + target) | 0 | 0 |
| duplicate UDI | 0 | 0 |
| invalid Type values | 0 | 0 |
| values outside physical ranges | 0 | 0 |
| process temp <= air temp | 0 | 0 |

The raw file was already clean, so no rows were removed. The cleaning code still handles the general case: invalid values become missing, and the pipeline imputes median (numeric) or most frequent (Type) using training folds only. This is also what lets the app survive blank or unknown inputs.

**Outliers (IQR and |Z| > 3).**

| feature | IQR outliers | \|Z\|>3 | failure rate among IQR outliers |
|---|---|---|---|
| Rotational speed | 418 | 164 | 8.4% (base rate 3.4%) |
| Torque | 69 | 25 | 89.9% |
| Air temp, process temp, tool wear | 0 | 0 | - |

**Decision: keep all outliers.** They are physically valid readings, and extreme torque and speed are exactly where failures occur (almost nine in ten extreme-torque rows fail). Removing them would delete the signal. 11 rows with tool wear above 240 min were also kept for the same reason. Tree models are insensitive to them, and scaling is fitted on training data only.

## 3. Exploratory data analysis

*Figures:* 01 distributions, 02 boxplots, 03 class and Type counts, 04 correlation heatmap, 05 speed vs torque scatter, 06 features vs target, 07 power vs wear, 08 pairplot.

**Findings (evidence-based).**

1. **Severe class imbalance.** Only 3.4% of rows fail, so always predicting "no failure" is 96.6% accurate while catching nothing. Accuracy is therefore not used for selection; PR-AUC, recall, precision and F1 are (Fig. 03).
2. **Failures sit in specific operating regimes.** 34% of failures have a temperature difference below 8.6 K together with speed below 1380 rpm, a regime holding only 1.1% of all rows; another 28% have mechanical power outside 3.5-9 kW (0.9% of rows). Fig. 05 and 07 show failures at the corners of the speed-torque and power-wear clouds, while raw features overlap heavily. This motivated the engineered features.
3. **Tool wear has a threshold effect and torque a U-shape.** Failure rate is 2.2-2.9% for wear up to 200 min and jumps to 15.5% above 200 min (762 rows). By torque quintile it is 11.5% in the top quintile, 2.4% in the lowest and only 0.5-0.6% in the middle (Fig. 06): both high torque (overstrain) and low torque at high speed (low power) are risky.
4. **Raw features are weak linear predictors; engineered ones are better.** Correlation with the target is at most +0.19 for torque and -0.04 for speed, while Wear x Torque (+0.19), Power (+0.18) and Temp diff (-0.11) carry the domain meaning. Mean Wear x Torque is 7188 for failures versus 4214 for non-failures. This predicts that a linear model will struggle (confirmed in section 5).
5. **Type and collinearity.** Failure rate falls with quality tier (L 3.9%, M 2.8%, H 2.1%), but H has only about 20 failures in total, so per-Type estimates are unstable (Fig. 03). VIF is at most 4.3 on raw inputs. After adding engineered features it is infinite for the temperature trio (Temp diff = Process - Air exactly) and up to 52 for torque, which matters for logistic regression coefficients but not for tree models.

**Quality checks.** No zero or negative torque and no process temperature below air temperature. Two of the missed failures later in the error analysis carry no failure-mode flag at all, which is a label inconsistency in the source data (`eda.py` now counts these rows in its quality checks).

**Risks for feature design.** Leakage (handled), very few positives (CV is noisy, so near-ties between models are not real differences), and synthetic hard thresholds that a real plant would not show.

## 4. Preprocessing and feature engineering

- **Split:** stratified 80/20 (train 8000, test 2000). The data has no time or group column, so a stratified random split is appropriate. All model selection uses 5-fold stratified cross-validation on the training set; the test set is used once at the end.
- **Pipeline:** imputation, scaling (numeric) and one-hot encoding (Type) are inside the pipeline, so they are fitted on training folds only.
- **Created features** (from the dataset's documented failure physics): `Temp diff = Process - Air` (heat dissipation), `Power = torque x rpm x 2pi/60` (power band), `Wear x Torque` (overstrain). Removed: `UDI`, `Product ID`, and the five failure-mode flags. Modified: none.
- **With vs without new features** (default models, same folds, average precision):

| model | raw only | raw + engineered | recall raw -> engineered |
|---|---|---|---|
| Logistic Regression | 0.469 | 0.501 | 0.20 -> 0.25 |
| Random Forest | 0.764 | 0.896 | 0.45 -> 0.82 |
| HistGradientBoosting | 0.805 | 0.885 | 0.66 -> 0.79 |

The new features help every model and help the tree models most. Caveat: the thresholds behind them come from the dataset documentation, so part of this gain is "knowing the generator" and would be smaller on real plant data.
- **Imbalance:** handled with `class_weight` as a tuned hyper-parameter inside CV (no resampling, so nothing can leak into validation folds).

## 5. Model building and training

| algorithm | why chosen |
|---|---|
| Logistic Regression | transparent linear baseline; tests whether the problem is linearly separable |
| Random Forest | bagged trees; captures non-linear regimes and interactions; robust |
| HistGradientBoosting | boosted trees; usually strongest on tabular data; different bias-variance profile from bagging |

All three use the same features and pipeline. Defaults were trained first, then tuned with randomized search (15 candidates, 5-fold CV, scoring = average precision, training data only).

| model | default AP | tuned AP | tuned CV recall | tuned CV F1 | fit time (s) | complexity |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.5005 | 0.5017 | 0.229 | 0.357 | 0.02 | 12 coefficients |
| Random Forest | 0.8955 | 0.9129 | 0.819 | 0.889 | 0.36 | 200 trees, 5200 nodes |
| HistGradientBoosting | 0.8848 | 0.9056 | 0.952 | 0.538 | 0.35 | 100 iterations, 1074 nodes |

Tuned parameters: LR C=0.53; RF 200 trees, max_depth 6, min_samples_leaf 2, no class weights; HGB learning rate 0.063, max_depth 3, 15 leaves, class_weight balanced.

**Reading the table.**
- Logistic Regression stays near AP 0.50: a single linear boundary cannot represent the regime rules (consistent with finding 4).
- Random Forest (0.913) and HistGradientBoosting (0.906) differ by less than the fold-to-fold standard deviation (about 0.025), so they are effectively tied. **Random Forest was selected** because it has the highest tuned CV average precision, needs no class weighting, and is fast.
- HGB's recall of 0.95 with F1 of 0.54 is a different operating point (balanced class weights produce many false alarms at a 0.5 cut-off), not a better model; average precision is threshold-free and was used for the comparison.
- Tuned CV recall and F1 are slightly optimistic because they use the tuning folds; the test set in section 6 is the honest estimate.

## 6. Evaluation, error analysis and reliability

**Threshold.** Chosen on out-of-fold predictions from training data only, assuming a missed failure costs 5 times a false alarm: **0.22** (the F1-optimal cut would be 0.48). The cost ratio is an assumption and can be changed in `train.py` (`COST_FN`).

**Final test results** (untouched test set, evaluated once):

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| 0.993 | 0.950 | 0.838 | 0.891 | 0.980 | 0.905 | 0.0065 |

Confusion matrix: TN 1929, FP 3, FN 11, TP 57 (Fig. 10). All success criteria are met (PR-AUC 0.905, recall 0.838, precision 0.950). Accuracy is shown for completeness only; the always-"no failure" baseline already reaches 0.966.

**Error analysis.**
- **What is missed.** The 11 missed failures are 9 tool-wear failures (TWF) and 2 failures with no failure-mode flag. Every heat-dissipation (29/29), power (13/13) and overstrain (16/16) failure in the test set was caught. TWF recall is 1 of 10.
- **Why TWF is missed.** In this dataset tool-wear failures happen at a random moment once wear is in roughly the 200-240 min zone. The failure rate in that zone is only about 15.5% (finding 3). With a 5:1 cost ratio the break-even point for raising an alert is about 1/(1+5) = 16.7%, which is just above 15.5%, so the cost-based threshold deliberately does not alert on the whole zone. Alerting on it would require a cost ratio above about 5.5:1 and would make roughly 85% of the alerts in that zone false alarms. This is a business decision, not a modelling defect, and it is shown in the what-if chart of the app.
- **Unflagged failures.** Rows 8506 and 9015 are labelled as failures but have no failure mode set. These are label inconsistencies in the source data, so no model can learn them. The 4 rows flagged RNF in the test set are labelled non-failures and are therefore not misses (11 = 9 + 2 accounts for every false negative).
- **False alarms.** Only 3, and all three have a temperature difference of exactly 8.6 K, which is the boundary of the heat-dissipation rule. With values rounded to one decimal the rule is ambiguous there, so these are understandable errors.
- **By product type.** Recall is 0.84 for L (32/38), 0.84 for M (21/25) and 0.80 for H (4/5). H has only 5 test failures, so one miss moves recall by 20 points; no conclusion about Type H should be drawn.

**Reliability.** The Brier score was 0.0060 for raw scores and 0.0064 after sigmoid calibration on out-of-fold data, so calibration did not help and **the output is reported as a risk score, not a probability**; the app labels it that way. Even a calibrated value would only reflect this dataset's 3.4% failure base rate and its generator, not real field failure rates.

## 7. Explainable AI

**Method.** Exact interventional Shapley values over the six raw inputs (64 coalitions, 40 training background rows), the same quantity SHAP estimates, computed by full enumeration so that it works with the whole pipeline (engineered features are credited to the raw inputs that build them). Cross-checked with permutation importance on the test set. Figures 11 (global), 12 (permutation) and 13 (local).

**Global behaviour.**

| feature | mean abs Shapley | permutation importance (drop in AP) |
|---|---|---|
| Torque | 0.0690 | 0.797 |
| Rotational speed | 0.0492 | 0.766 |
| Air temperature | 0.0375 | 0.423 |
| Process temperature | 0.0304 | 0.263 |
| Tool wear | 0.0216 | 0.412 |
| Type | 0.0052 | 0.082 |

In plain language: the model mainly looks at torque and speed (together they define power and, with wear, overstrain), then at the two temperatures (together they define the temperature difference), then tool wear.

**Comparison with domain knowledge.** This matches the failure physics: power failures depend on torque x speed, overstrain on wear x torque, heat dissipation on the temperature gap at low speed. Air and process temperature rank high individually only because their difference matters. The two methods disagree on Type (small Shapley, larger permutation importance): the overstrain limit differs by product type (11,000, 12,000 and 13,000), so Type matters through an interaction that averaging over 40 background rows dilutes. This is a known limit of attribution methods and a reason to read both views.

**Local behaviour** (Fig. 13; the app shows the same chart for any input).
- *Detected failure* (score 1.00, average machine 0.029): pushed up mainly by torque 68.2 Nm and air temperature 301.7 K.
- *Missed failure* (score 0.001): tool wear 198 min and process temperature 308.0 K push risk up, but torque 38.2 Nm and air temperature 298.4 K push it down, so the model sees a near-threshold wear value without the supporting regime. This is the TWF situation described in section 6.
- *Normal machine* (score 0.002): torque 62.7 Nm and Type L push up, but speed 1345 rpm and wear 153 min push down; power (about 8.8 kW) and Wear x Torque (about 9.6k) remain below their limits.

**SHAP library cross-check.** To show the library itself, `shap_plot.py` runs SHAP (permutation explainer, independent masker with the 40 training background rows) on the saved full pipeline and explains 200 randomly drawn rows. Figure 14 (`14_shap_summary.png`) is the summary (beeswarm) plot and Figure 15 (`15_shap_bar.png`) the mean |SHAP| bar chart. The ranking matches the exact Shapley table above: torque 0.078, speed 0.047, air temperature 0.046, process temperature 0.036, tool wear 0.021, Type 0.004 (risk-score units). In the summary plot, high torque (red) and high tool wear push the risk up. Speed and the two temperatures have mixed colours on both sides of zero, as expected when failures depend on regimes and differences between inputs rather than on one monotonic effect.

**Bias and limitations.** Explanations describe the model, not physical causes. Correlated inputs share credit. The data is synthetic, so the model partly learns the generator's rules. Type H and the TWF regime have too few examples for reliable conclusions.

## 8. Application and deployment (Streamlit)

- **Saved model:** the complete fitted pipeline (feature engineering, imputation, scaling, encoding, Random Forest) is saved with `joblib` in `artifacts/model.joblib`, with `metadata.json` (threshold, training ranges, calibration decision) and a small background sample for explanations. The app reloads these at start-up.
- **Interface:** a form for product type and the five readings, an "Assess risk" button, the score, the alert threshold, an ALERT / no-alert banner, a "Why this score?" Shapley chart with a plain-language sentence, a what-if chart of score against tool wear, and an expander with global importance and limitations.
- **Validation:** missing fields, non-numeric text, values outside physical ranges (blocked with a clear message), unknown product types, and a warning when a value is outside the training range (the what-if chart marks the extrapolated region). Nothing crashes on bad input.
- **Same schema:** training and app import the same `common.py` (columns, feature engineering, pipeline), so the feature schema cannot drift.
- **Score labelling:** shown as "Failure risk SCORE (not a calibrated probability)" because calibration did not improve the Brier score. Regression-style uncertainty is not applicable to this classification task.
- **Launch:** `run.bat` (Windows) or `run.command` (Mac/Linux) sets up the environment, trains if needed and starts the app; manual commands are in `README.md`.

## 9. Limitations and future work

Synthetic data with simplified failure rules; only 339 failures, so cross-validation is noisy and per-Type or per-failure-mode conclusions are fragile; the 5:1 cost ratio is an assumption; TWF failures are largely random in this data and cannot be predicted individually; no timestamps, so no time-aware validation was possible. With real logs I would add rolling-window features, a time-aware split, drift monitoring, and calibrate the threshold with real maintenance and downtime costs.

## 10. Reproducibility and submission contents

`common.py`, `eda.py`, `train.py`, `app.py`, `shap_plot.py`, `eda_auto.py`, `pca_analysis.py`, `requirements.txt`, `README.md`, `run.bat` / `run.command`; generated: `artifacts/` (model, metadata), `reports/results.md`, `reports/eda_findings.md`, `reports/figures/`. Fixed random seed 42. Dataset: AI4I 2020 Predictive Maintenance, UCI Machine Learning Repository.

## 11. Optional extras: automatic EDA report and PCA

The requirements list two optional items. Both are implemented as scripts that regenerate their outputs from data/ai4i2020.csv.

**Automatic EDA report.** `eda_auto.py` builds a full ydata-profiling report (reports/eda_auto_report.html, open it in a browser) on the cleaned data with the three engineered features added; identifiers and the leaking failure-mode flags are excluded. It covers distributions, missing values, duplicates, interactions and correlations (Pearson, Spearman and the automatic mixed-type measure). Its automatic alerts agree with the manual EDA in section 3: IMBALANCE on Machine failure (3.4% positives), HIGH_CORRELATION for the raw and engineered inputs (the engineered features are functions of the raw ones, see the VIF discussion), and ZEROS for Tool wear (0 min means a new tool, a valid value) and Wear x Torque. It reports no missing values or duplicates, matching section 2. It adds no new problem, so no cleaning decision changed.

**PCA.** `pca_analysis.py` standardises the 8 numeric columns (5 raw and 3 engineered) and fits PCA; the target is used only to colour the plots (Figures 16 to 18, numbers in reports/pca_results.md).

**Variance.** The first 3 components explain 87.6% of the variance and the first 4 explain 96.8% (PC1 37.7%, PC2 28.3%, PC3 21.6%, PC4 9.2%). The remaining four add only 3.2%, because the engineered columns are functions of the raw ones.

**Meaning of the components.** PC1 is mechanical load (torque +0.55, power +0.54, speed -0.51). PC2 is thermal level (air temperature +0.66, process temperature +0.56, temperature difference -0.49). PC3 is wear (tool wear +0.72, wear x torque +0.59).

**Class structure.** Failures sit at higher PC1 (mean 1.6 versus -0.06 for non-failures) and slightly higher PC2 (0.8 versus -0.03), but they overlap heavily with normal rows in the two-dimensional projection (Fig. 17), and a second small group of failures lies at very low PC1 (low speed and low power). The two classes are therefore not separable by a linear projection, which agrees with the weak linear baseline in section 5.

**Does PCA help the model?** No. With PCA fitted inside each training fold (5-fold CV on all 10,000 rows, same Random Forest settings), average precision is 0.890 without PCA, 0.496 with 2 components, 0.605 with 3, 0.620 with 4 and 0.710 with all 8 components (a pure rotation), with fold standard deviations of 0.014 to 0.057. The gaps are far larger than the noise. A likely reason, offered as interpretation and not tested further: PCA orders axes by variance, whereas failures are defined by thresholds on specific inputs and their combinations (finding 2), and rotating the axes blurs those thresholds for tree models.

**Decision.** PCA is kept for visualisation and understanding only; the final model uses the original and engineered features. These CV numbers use all rows and are exploratory, so the no-PCA value (0.890) differs slightly from the training-set CV in section 5 (0.896).
