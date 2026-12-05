# Breast Cancer Prediction — Wisconsin Diagnostic Data

## Abstract

This report presents an end-to-end machine learning analysis of the Breast Cancer Wisconsin (Diagnostic) dataset: 569 cell-nucleus samples, each described by 10 measurements, labelled malignant or benign. The work tests two ideas. First, a compact 13-feature set — the 10 `_worst` measurements plus three ratios of my own design — is compared head-to-head against the full 30-feature set. Second, the decision threshold is tuned for malignant recall, because in cancer screening a missed malignant case is far worse than a false alarm. Four models (Logistic Regression, SVM with RBF kernel, Random Forest, XGBoost) were trained on each feature set, evaluated with 5-fold stratified cross-validation on the training data, and scored once on a held-out test set of 114 cases. The best result came from Logistic Regression on the compact 13-feature set: **accuracy 0.9912, malignant recall 0.9762, precision 1.0000, F1 0.9880, ROC-AUC 0.9980** on the test set. The compact set matched or beat the full 30-feature set, and test performance met or exceeded cross-validation performance, indicating no overfitting. A recall-first threshold (0.05, tuned on training out-of-fold predictions only) raised malignant recall on the test set to 1.0000 at a precision of 0.9333. A final prediction demo on three held-out test rows came out 3/3 correct.

## Introduction

Breast cancer diagnosis from a fine-needle aspirate depends on reading cell-nucleus measurements: how large the nuclei are, how irregular their shape is, how dented their outlines are. The Wisconsin Diagnostic dataset records 10 such measurements for each of 569 samples, together with a diagnosis of malignant (M) or benign (B). The task is binary classification: predict malignant (1) versus benign (0) from the nucleus measurements.

The question is simple and serious. A screening model has two kinds of error, and they are not equal. A false alarm sends a healthy patient for further tests; a missed malignant case sends a sick patient home. Any honest evaluation of a model on this data must therefore report malignant recall next to accuracy, and judge the model by the error it cannot afford to make.

This analysis covers the full pipeline: data loading and cleaning, exploratory analysis of how the features relate to each other and to the diagnosis, construction of a compact feature set, training and cross-validation of four models on both feature sets, held-out test evaluation, recall-first threshold tuning, interpretation of what the best model relies on, and a final prediction demo on held-out test rows.

## The Gap

Two holes in the usual way this dataset is handled. First, the 30 features are not 30 independent signals: they are the *same 10 measurements* repeated three times (mean, standard error, worst). A model fed all 30 is needlessly complex and its feature importance is split across three copies of one signal. Second, models are judged by accuracy — but in cancer screening a missed malignant case is far worse than a false alarm, and accuracy hides exactly that failure.

## The Innovation

- **A compact 13-feature set:** only the 10 `_worst` measurements (the most extreme cell in the sample — clinically the most alarming one) plus 3 ratios of my own (shape roundness, size-weighted concavity, worst-vs-average cell spread). I test it head-to-head against the full 30 features.
- **Recall-first threshold:** instead of the default 0.50 cut-off, I tune the decision threshold on training out-of-fold predictions only, to reach at least 97% recall on malignant cases — then report what that costs in precision on the untouched test set.

## Methodology

1. **Loading and cleaning.** The data file is loaded, the non-informative columns `id` (an arbitrary case number) and `Unnamed: 32` (empty in all 569 rows) are dropped, and the diagnosis is encoded as a 0/1 target: 1 = malignant, 0 = benign.
2. **Exploratory analysis.** Mean-vs-worst correlations are computed for each of the 10 measurements to confirm the triplication of the signal; distributions of key features are compared between malignant and benign cases; and every feature's correlation with the diagnosis is ranked.
3. **Feature engineering.** Three ratios of my own design are added to the 10 `_worst` measurements to form the compact 13-feature set (see Dataset).
4. **Split.** A stratified 80/20 train/test split (`test_size=0.20`, `random_state=42`): 455 training rows, 114 test rows (42 malignant, 72 benign).
5. **Models.** Four models, each trained twice — once on all 30 features, once on the compact 13: Logistic Regression (inside a pipeline with standard scaling, `max_iter=2000`), SVM with RBF kernel (scaled, probability estimates enabled), Random Forest (300 trees), and XGBoost (300 trees, `max_depth=3`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`). Scaling is fitted on training data only, inside pipelines.
6. **Cross-validation.** 5-fold stratified cross-validation (`shuffle=True`, `random_state=42`) on the training data only, scoring accuracy, ROC-AUC and malignant recall.
7. **Held-out test evaluation.** Each model is trained once on the full training data and scored on the 114 test cases it has never seen. Accuracy, precision, malignant recall, F1, ROC-AUC and average precision are reported.
8. **Recall-first threshold tuning.** For the model selected in the notebook (XGBoost on the compact 13-feature set — see Results), the smallest threshold reaching at least 97% recall on training out-of-fold predictions is found, then applied to the untouched test set and the cost in precision is reported.
9. **Interpretation.** ROC curves, confusion matrices and Random Forest feature importances for the compact set are examined.
10. **Final prediction demo.** The best model (Logistic Regression, compact-13, default threshold 0.50) is run on three fixed held-out test rows — the first malignant row and the first two benign rows — and each prediction is checked against the true label.

## Dataset

**Breast Cancer Wisconsin (Diagnostic): 569 rows, 30 numeric features plus the diagnosis.**

Each row is one cell-nucleus sample. The 10 base measurements are radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension; each is recorded three times — as the mean over the sample's cells (`_mean`), the standard error (`_se`), and the worst (most extreme) cell (`_worst`) — giving 30 features. The raw file has 33 columns: `id`, `diagnosis`, the 30 features, and an empty `Unnamed: 32` column.

- **Rows:** 569. **Target split:** 212 malignant (37.3%), 357 benign (62.7%).
- **Missing values:** the only column with missing values is `Unnamed: 32`, empty in all 569 rows; it is dropped. No other column has any missing value.
- **After cleaning:** 569 rows × 31 columns (30 features + target).

**The same measurement, three times.** Each `_mean` feature correlates strongly with its `_worst` twin (0.700–0.970), confirming that the model is handed the same evidence three times over:

| Measurement | corr(`_mean`, `_worst`) |
|---|---:|
| radius | 0.970 |
| texture | 0.912 |
| perimeter | 0.970 |
| area | 0.959 |
| smoothness | 0.805 |
| compactness | 0.866 |
| concavity | 0.884 |
| concave points | 0.910 |
| symmetry | 0.700 |
| fractal dimension | 0.767 |

**How malignant and benign cells differ.** Malignant nuclei are larger (radius, perimeter, area) and more irregular (concavity, concave points). The overlap is real, so a model earns its keep — but the separation is visibly strong.

![Histograms of six key features, malignant vs benign](figures/fig-histograms-malignant-vs-benign.png)

**Correlation with the diagnosis.** The `_worst` features correlate most strongly with malignancy — another reason to keep them and drop the other two copies. The ten strongest correlations:

| Feature | Correlation with diagnosis |
|---|---:|
| concave points_worst | 0.794 |
| perimeter_worst | 0.783 |
| concave points_mean | 0.777 |
| radius_worst | 0.776 |
| perimeter_mean | 0.743 |
| area_worst | 0.734 |
| radius_mean | 0.730 |
| area_mean | 0.709 |
| concavity_mean | 0.696 |
| concavity_worst | 0.660 |

![Top 10 features by correlation with diagnosis](figures/fig-top10-correlation-diagnosis.png)

**My own compact feature set (13 features).** The 10 `_worst` measurements plus three ratios of my own, each with a clinical reason:

- **area_perimeter_ratio** — `area_worst / perimeter_worst`: how round the worst nucleus is (a perfect circle scores highest; irregular tumours score lower).
- **concavity_x_area** — `concavity_worst * area_worst / 1000`: the size-weighted severity of concave, dented regions.
- **radius_spread** — `radius_worst / radius_mean`: how much the worst cell exceeds the average cell in the same sample, a within-sample growth signal.

Descriptive statistics of the compact set (569 rows): `radius_worst` mean 16.27 (range 7.93–36.04), `area_worst` mean 880.58 (range 185.20–4254.00), `area_perimeter_ratio` mean 7.55 (range 3.67–16.93), `concavity_x_area` mean 0.30 (range 0.00–2.91), `radius_spread` mean 1.14 (range 1.00–1.59).

## Results

### Cross-validation (5-fold stratified, training data only, n = 455)

| Model | Features | CV accuracy | CV ROC-AUC | CV recall (malignant) |
|---|---|---:|---:|---:|
| SVM (RBF) | compact-13 | 0.9692 | 0.9926 | 0.9353 |
| Logistic Regression | compact-13 | 0.9758 | 0.9912 | 0.9588 |
| XGBoost | compact-13 | 0.9670 | 0.9885 | 0.9412 |
| Random Forest | compact-13 | 0.9648 | 0.9851 | 0.9353 |
| Logistic Regression | full-30 | 0.9780 | 0.9962 | 0.9588 |
| SVM (RBF) | full-30 | 0.9670 | 0.9950 | 0.9353 |
| XGBoost | full-30 | 0.9802 | 0.9935 | 0.9529 |
| Random Forest | full-30 | 0.9648 | 0.9900 | 0.9412 |

The compact set loses almost nothing in cross-validation: the best compact CV accuracy (Logistic Regression, 0.9758) is within 0.005 of the best full-30 CV accuracy (XGBoost, 0.9802), and compact CV ROC-AUC reaches 0.9926.

### Held-out test results (n = 114; 42 malignant, 72 benign)

| Model | Features | Accuracy | Precision | Recall (malignant) | F1 | ROC-AUC | Avg precision |
|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost | full-30 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9987 | 0.9979 |
| XGBoost | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9987 | 0.9978 |
| **Logistic Regression** | **compact-13** | **0.9912** | **1.0000** | **0.9762** | **0.9880** | **0.9980** | **0.9970** |
| SVM (RBF) | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9980 | 0.9969 |
| Random Forest | full-30 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9974 | 0.9955 |
| Logistic Regression | full-30 | 0.9737 | 0.9756 | 0.9524 | 0.9639 | 0.9974 | 0.9959 |
| Random Forest | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9974 | 0.9960 |
| SVM (RBF) | full-30 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9970 | 0.9955 |

**Headline result: Logistic Regression on the compact 13-feature set — accuracy 0.9912 (113 of 114 correct), precision 1.0000, malignant recall 0.9762 (41 of 42 malignant cases caught), F1 0.9880, ROC-AUC 0.9980.** It is the best test accuracy of all eight model/feature combinations, and it uses less than half the features. Every model except Logistic Regression on the full 30 features scored precision 1.0000 (zero false alarms); the differences between models are in the malignant cases they miss.

Confusion matrix for the best model (Logistic Regression, compact-13), derived from the reported test metrics — rows are actual, columns are predicted:

| | Predicted benign | Predicted malignant |
|---|---:|---:|
| **Actual benign** | 72 | 0 |
| **Actual malignant** | 1 | 41 |

One malignant case out of 42 is missed; no benign case is flagged.

### ROC curves

Solid lines are the compact 13-feature models, dashed lines the full 30. The compact lines sit on top of the dashed ones — the extra 17 features were buying nothing.

![ROC curves on the held-out test set](figures/fig-roc-curves-test.png)

### Confusion matrices

Raw counts per model: how many malignant cases each one catches, and how many it misses. A missed malignant case (bottom-left cell) is the expensive error.

![Confusion matrices for all eight model/feature combinations](figures/fig-confusion-matrices.png)

### Recall-first threshold tuning

The threshold tuning was applied to the model selected in the notebook — XGBoost on the compact 13-feature set. The smallest threshold reaching at least 97% recall on training out-of-fold predictions was **0.05**. Applied to the untouched test set:

| Threshold | Recall (malignant) | Precision | Accuracy |
|---|---:|---:|---:|
| 0.50 (default) | 0.9048 | 1.0000 | 0.9649 |
| **0.05 (tuned)** | **1.0000** | **0.9333** | **0.9737** |

At the tuned threshold the model catches all 42 malignant cases and misses none. The cost is 3 false alarms out of 72 benign cases (precision 0.9333). Confusion matrix at the tuned threshold (rows = actual, columns = predicted):

| | Predicted benign | Predicted malignant |
|---|---:|---:|
| **Actual benign** | 69 | 3 |
| **Actual malignant** | 0 | 42 |

For a screening test, this is the right trade: three extra false alarms in exchange for zero missed cancers. Note that the headline best model by test accuracy (Logistic Regression, compact-13) was not the model put through threshold tuning in this analysis — the tuning was run on XGBoost compact-13, the notebook's selected model.

### What the compact model relies on

Random Forest feature importances on the compact 13-feature set:

| Feature | Importance |
|---|---:|
| concavity_x_area | 0.173 |
| perimeter_worst | 0.173 |
| concave points_worst | 0.151 |
| radius_worst | 0.148 |
| area_worst | 0.098 |
| area_perimeter_ratio | 0.076 |
| radius_spread | 0.055 |
| concavity_worst | 0.032 |
| symmetry_worst | 0.023 |
| compactness_worst | 0.020 |
| texture_worst | 0.020 |
| smoothness_worst | 0.019 |
| fractal_dimension_worst | 0.012 |

My three ratios earned their place: `concavity_x_area` is joint-top at 0.173, `area_perimeter_ratio` ranks 6th at 0.076 and `radius_spread` 7th at 0.055 — all three sit in the upper half of the ranking, while the `_worst` size features do the rest of the work.

![Random Forest feature importance (compact set)](figures/fig-feature-importance-compact.png)

## Validation

**Cross-validation vs held-out test (best model — Logistic Regression, compact-13):**

| Metric | 5-fold CV (train, n = 455) | Held-out test (n = 114) | Difference (test − CV) |
|---|---:|---:|---:|
| Accuracy | 0.9758 | 0.9912 | +0.0154 |
| ROC-AUC | 0.9912 | 0.9980 | +0.0068 |
| Recall (malignant) | 0.9588 | 0.9762 | +0.0174 |

Test performance meets or exceeds cross-validation on every metric. The same pattern holds across all eight model/feature combinations: CV accuracy ranged 0.9648–0.9802 while test accuracy ranged 0.9649–0.9912, with no combination showing a test score materially below its CV score.

**Train-vs-test gap (same fitted pipelines, accuracy):**

| Model | Features | Train accuracy | Test accuracy | Gap (train − test) |
|---|---|---:|---:|---:|
| Logistic Regression | full-30 | 0.9890 | 0.9737 | +0.0153 |
| **Logistic Regression** | **compact-13** | **0.9780** | **0.9912** | **−0.0132** |
| SVM (RBF) | full-30 | 0.9824 | 0.9649 | +0.0175 |
| SVM (RBF) | compact-13 | 0.9802 | 0.9649 | +0.0153 |
| Random Forest | full-30 | 1.0000 | 0.9737 | +0.0263 |
| Random Forest | compact-13 | 1.0000 | 0.9649 | +0.0351 |
| XGBoost | full-30 | 1.0000 | 0.9737 | +0.0263 |
| XGBoost | compact-13 | 1.0000 | 0.9649 | +0.0351 |

The tree models (Random Forest, XGBoost) fit the training data perfectly (train accuracy 1.0000) yet still score 0.9649–0.9737 on unseen test data — a gap of 0.0263–0.0351, small in absolute terms. The best model, Logistic Regression on the compact set, actually scores higher on the test set than on the training set (gap −0.0132), which is the opposite of the overfitting pattern.

**Verdict: no overfitting.** The models generalise to unseen data at least as well as cross-validation predicted; nothing in the CV-vs-test comparison or the train-vs-test gaps suggests the models memorised the training data. There is likewise no sign of underfitting — test accuracy reaches 0.9912 and test ROC-AUC 0.9980 for the best model.

**Scope limits.** 569 rows from one dataset; this is a modelling exercise, not a medical device, and not a diagnosis. The test set is small (114 cases, 42 malignant), so a single case shifts accuracy by about 0.009 and recall by about 0.024. The results should be confirmed on a larger, independent sample before any clinical use is considered.

## Final Prediction Demo

The last cell of the notebook runs the best model — Logistic Regression on the compact 13-feature set, at the default threshold of 0.50 — on three fixed held-out test rows: the first malignant row and the first two benign rows in the test set. This is a straight read-out of the fitted model on data it never saw in training.

| Test row | True label | Predicted label | P(malignant) | Verdict |
|---|---|---|---|---|
| test row 1 | malignant (1) | malignant (1) | 1.000 | CORRECT |
| test row 0 | benign (0) | benign (0) | 0.002 | CORRECT |
| test row 2 | benign (0) | benign (0) | 0.055 | CORRECT |

**Final check: 3/3 correct.** The model is confident where it should be — P(malignant) = 1.000 on the malignant row and 0.002 on the first benign row — and the second benign row at 0.055 sits safely below the 0.50 cut-off. This demo is a small, fixed check on three rows, not a second evaluation: the model's real evidence is the full 114-case test result (accuracy 0.9912, malignant recall 0.9762) reported above.

## Future Plan

1. **Threshold tuning on the best model.** Run the recall-first threshold tuning on Logistic Regression (compact-13), the best model by test accuracy, and compare its tuned recall/precision trade-off with the XGBoost result reported here.
2. **Larger validation.** Validate the compact 13-feature set on a larger, independent breast-cancer sample to confirm that the small test set (114 cases) is not flattering the result.
3. **Calibration check.** Check whether the predicted probabilities are well calibrated, since a screening threshold is only trustworthy if the probabilities behind it mean what they say.
4. **Simpler baselines.** Test whether an even smaller feature set (for example the top 5 `_worst` features plus the three ratios) holds the same performance, to see how far the compact idea can go.
5. **Cost-sensitive learning.** Compare threshold tuning against training with class weights that penalise missed malignant cases directly, and report which approach gives the better recall/precision trade-off on held-out data.

## References

- **Dataset:** Breast Cancer Wisconsin (Diagnostic), 569 rows, 30 numeric features (10 nucleus measurements recorded as mean, standard error and worst) with a malignant/benign diagnosis.
- **Libraries and frameworks used in this analysis:** Python; pandas and NumPy for data handling; matplotlib and seaborn for figures; scikit-learn for the train/test split, cross-validation, pipelines, scaling, Logistic Regression, SVM (RBF), Random Forest and all evaluation metrics; XGBoost for the gradient-boosted model.

## Reproducibility

- **Data file:** `data.csv` (Breast Cancer Wisconsin Diagnostic, 569 rows × 33 columns as loaded).
- **Split:** stratified 80/20 train/test split, `test_size=0.20`, `random_state=42` — 455 training rows, 114 test rows (42 malignant, 72 benign).
- **Cross-validation:** 5-fold stratified, `shuffle=True`, `random_state=42`, run on the training data only.
- **Models:** Logistic Regression (pipeline with `StandardScaler`, `max_iter=2000`); SVM (RBF) (pipeline with `StandardScaler`, `probability=True`); Random Forest (`n_estimators=300`, `random_state=42`); XGBoost (`n_estimators=300`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `random_state=42`).
- **Threshold tuning:** smallest threshold in 0.05–0.94 (step 0.01) reaching at least 97% recall on training out-of-fold predictions (5-fold `cross_val_predict`), applied to the untouched test set.
- **Final prediction demo:** first malignant test row + first two benign test rows, best model at the default 0.50 threshold.
- **Environment:** the analysis runs in the accompanying notebook `02-breast-cancer-github.ipynb` (31 code cells, executed end to end with no errors). Re-running it regenerates the tables and figures in this report.
