# Breast Cancer Prediction — Wisconsin Diagnostic Dataset

## Complete Report — Repo 02 of the GitHub 200-Notebooks Project

**Notebook:** `breast-cancer-wisconsin-97.ipynb` (46 cells, all code — 0 markdown cells,
executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Split seed (source):** 50 — the source notebook's own `random_state`
**Model / CV seed:** 42

**What changed in this rebuild (29 November 2026):** the notebook was rebuilt
from scratch with renamed variables and its own code structure, a full 30-cell
EDA was added, and Logistic Regression and Random Forest were added alongside
the source's SVM so the three models can be compared. The training pipeline
and results of the source baseline are kept the same: the same data file, the
same 30 features, the same 80/20 split (`random_state=50`, no stratification,
exactly as in the source), and the same SVM (`kernel="linear"`, no scaling).
No numbers are invented and nothing in the source pipeline was changed.

**Notebook format note (user rule, 29 November 2026):** the `.ipynb` contains
**code cells only — 0 markdown cells**. All explanation, tables and findings
live in this report and in `README.md`, not in the notebook. The 30 EDA cells
are code cells; each one prints `EDA N` as its first output line.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/shravanraikar/breast-cancer-prediction-using-svm-98-accuracy |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/02-breast-cancer/breast-cancer-prediction-using-svm-98-accuracy.ipynb` (4,951 bytes, as downloaded) |
| Author | shravanraikar (Shravan Raikar, Kaggle username) |
| Published | 2021-05-31 |
| License | Apache 2.0 |
| Dataset used by the source | Breast Cancer Wisconsin (Diagnostic) Data Set |
| Models in the source | SVM only (`SVC(kernel="linear")`) |
| Claimed accuracy | **98%** — stated in the notebook title ("Breast Cancer Prediction using SVM 98% accuracy") |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by shravanraikar, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the extra models, the validation tables and this report are new work
built on it. The source notebook is kept unchanged in `_source-archive/02-breast-cancer/`
for audit only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**6 code cells, 0 markdown cells and 0 stored outputs** (all execution counts
are empty). That means **no accuracy or other result can be read from the file
itself** — the only claim is the "98%" in the title. Section 5 therefore
compares that title claim with the numbers produced by re-running the source's
exact code path (same data file, same split seed, same model). Nothing in this
report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cell 0:** imports (numpy, pandas) and lists the files under `/kaggle/input`.
- **Cell 1:** imports `train_test_split`, `SVC`, `matplotlib`, `metrics`; loads
  `/kaggle/input/breast-cancer-wisconsin-data/data.csv`; shows `df.head()`.
- **Cell 2:** prints the column list.
- **Cell 3:** selects the 30 feature columns as `x` and `diagnosis` as `y`.
- **Cell 4:** `classifier = SVC(kernel="linear")`; `train_test_split(x, y,
  train_size=0.8, test_size=0.2, random_state=50)` — **no stratification, no
  scaling**; fits the classifier.
- **Cell 5:** prints the confusion matrix and `classifier.score(x_test, y_test)`.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Breast Cancer Wisconsin (Diagnostic) Data Set |
| Source used for this reproduction | Kaggle dataset `uciml/breast-cancer-wisconsin-data`, downloaded with the Kaggle CLI (the same dataset the source notebook reads from `/kaggle/input/breast-cancer-wisconsin-data/data.csv`) |
| Dataset license | CC-BY-NC-SA-4.0 (reported by the Kaggle CLI at download) |
| Local copy in this repo | `data/data.csv` (569 rows, 125,204 bytes) |
| Rows | **569** |
| Columns | **33 as downloaded** — `id`, `diagnosis`, 30 feature columns, `Unnamed: 32` |
| Features used | **30** — 10 measurements (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal_dimension`) each as `_mean`, `_se`, `_worst` |
| Target | `diagnosis`: **M** = malignant, **B** = benign. Encoded as `target`: 1 = malignant (positive class), 0 = benign |
| Target distribution | M (malignant): **212 (37.3%)**; B (benign): **357 (62.7%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every feature column.** The extra column `Unnamed: 32` is NaN in all 569 rows — it is an empty trailing column, not data, and is dropped together with `id` before training |
| Zeros | 13 zeros each in `concavity_mean`, `concave points_mean`, `concavity_se`, `concave points_se`, `concavity_worst`, `concave points_worst` — these are real measured zeros (a tumour can have zero concavity), not missing values, so nothing is imputed |
| Train / test split | 80/20, **random_state=50, no stratification — exactly the source's split** → train **455** (282 benign, 173 malignant), test **114** (75 benign, 39 malignant) |

Descriptive statistics for key features (full table: `outputs/tables/dataset_summary.csv`):

| Feature | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| radius_mean | 14.13 | 3.52 | 6.98 | 11.70 | 13.37 | 15.78 | 28.11 |
| texture_mean | 19.29 | 4.30 | 9.71 | 16.17 | 18.84 | 21.80 | 39.28 |
| perimeter_mean | 91.97 | 24.30 | 43.79 | 75.17 | 86.24 | 104.10 | 188.50 |
| area_mean | 654.89 | 351.91 | 143.50 | 420.30 | 551.10 | 782.70 | 2501.00 |
| concave points_worst | 0.11 | 0.07 | 0.00 | 0.06 | 0.10 | 0.16 | 0.29 |
| radius_worst | 16.27 | 4.83 | 7.93 | 13.01 | 14.97 | 18.79 | 36.04 |
| area_worst | 880.58 | 569.36 | 185.20 | 515.30 | 686.50 | 1084.00 | 4254.00 |

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells** (cells 3–32), each printing
`EDA N` as its first output line. Every cell produces a real output (table or
chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot
change the training data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 569 rows × 33 columns; `id`, `diagnosis`, 30 numeric features, empty `Unnamed: 32` |
| 2 | First 10 rows | `head(10)` | Real cases; `id` values are large arbitrary numbers, not row order |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` of the 30 features | Mean radius_mean ≈ 14.13, mean area_mean ≈ 654.89; area_worst max 4254 |
| 5 | Target balance | Counts, % and bar chart | Benign 357 (62.7%) vs malignant 212 (37.3%) |
| 6 | Missing values | Literal NaNs and zero counts | 0 NaNs in all features; `Unnamed: 32` is 100% NaN; 13 real zeros in concavity / concave-points columns |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; diagnosis has 2 values; radius_mean 6.98–28.11 |
| 8 | Histograms of all features | 30 histograms | Size features (radius/area/perimeter) are right-skewed; `_se` features have long tails |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 30 boxplots | Most outliers in area_se (65), radius_se (38), perimeter_se (38); concave points_worst has 0 |
| 10 | Correlation matrix (numbers) | Full 31×31 correlation table | Size features correlate ~0.7–0.8 with the target; `_se` features much less |
| 11 | Correlation heatmap | Heatmap, mean features + target | Same story as EDA 10: the `_mean` size features cluster together |
| 12 | radius_mean distribution by diagnosis | Histograms + KDE by diagnosis | Malignant median 17.33 vs benign 12.20 |
| 13 | area_mean distribution by diagnosis | Histograms + KDE by diagnosis | Malignant mean 978.38 vs benign 462.79 — more than double |
| 14 | concave points_worst by diagnosis | Histograms + KDE by diagnosis | Strongest single separator (correlation 0.794) |
| 15 | radius_mean vs area_mean by diagnosis | Scatter plot, coloured by diagnosis | The two size features move together (r = 0.987); malignant points sit up and right |
| 16 | perimeter_worst vs area_worst by diagnosis | Scatter plot, coloured by diagnosis | Same pattern for the `_worst` size pair (r = 0.978) |
| 17 | Boxplot — radius_mean by diagnosis | Boxplot | Malignant box sits clearly higher; medians 17.33 vs 12.20 |
| 18 | Boxplot — concave points_mean by diagnosis | Boxplot | Malignant median 0.086 vs benign 0.023 |
| 19 | Group means by diagnosis | Mean per feature, both groups | Malignant higher on every size/shape feature; biggest gaps: area_worst +863, area_mean +516, perimeter_worst +54; fractal_dimension_mean identical (0.06 vs 0.06) |
| 20 | Pair relationships | Pair plot (radius_mean, area_mean, concave points_mean, perimeter_mean) | Size features separate the groups best; concave points_mean adds separation |
| 21 | texture_mean by diagnosis | Summary + histogram by diagnosis | Malignant mean 21.60 vs benign 17.91; overlap is large — weak alone |
| 22 | smoothness_mean by diagnosis | Summary + histogram by diagnosis | Means almost equal (0.10 vs 0.09); weak alone |
| 23 | compactness_mean and concavity_mean by diagnosis | Summary + boxplots by diagnosis | Concavity mean 0.16 vs 0.05; compactness mean 0.15 vs 0.08 |
| 24 | fractal_dimension_mean by diagnosis | Summary + histogram by diagnosis | Means identical (0.06 vs 0.06) — the weakest feature (correlation −0.013) |
| 25 | Correlation of every feature with target, ranked | Ranked table + bar chart | concave points_worst 0.794, perimeter_worst 0.783, concave points_mean 0.777, radius_worst 0.776, perimeter_mean 0.743, area_worst 0.734, radius_mean 0.730, area_mean 0.709; weakest: texture_se −0.008, symmetry_se −0.007, fractal_dimension_mean −0.013 |
| 26 | radius_mean bins vs malignant rate | Bands + rate table and chart | ≤12: 0.035 (n=171); 12–14: 0.157 (n=166); 14–16: 0.495 (n=91); 16–18: 0.878 (n=49); >18: 1.000 (n=92) |
| 27 | area_mean bins vs malignant rate | Bands + rate table and chart | ≤400: 0.025 (n=118); 400–600: 0.129 (n=217); 600–800: 0.495 (n=97); 800–1000: 0.911 (n=45); >1000: 1.000 (n=92) |
| 28 | concave points_worst bins vs malignant rate | Bands + rate table and chart | ≤0.05: 0.014 (n=73); 0.05–0.10: 0.040 (n=199); 0.10–0.15: 0.339 (n=112); 0.15–0.20: 0.930 (n=100); >0.20: 1.000 (n=72) |
| 29 | radius_worst quartiles vs malignant rate | Quartiles + rate table and chart | Q1: 0.007; Q2: 0.035; Q3: 0.461; Q4: 0.993 — the top quarter is almost all malignant |
| 30 | id column check | Correlation of id with target + malignant rate by id quartile | id–target correlation 0.0398; rates by quartile 0.483 / 0.338 / 0.275 / 0.394 — no pattern, id carries no signal and is correctly dropped |

**Main EDA conclusions:** the size features (radius, perimeter, area — especially
the `_worst` values) and the concave-points features separate malignant from
benign almost on their own: radius_mean above 18 is malignant in 92 of 92 cases,
area_mean above 1000 in 92 of 92, concave points_worst above 0.20 in 72 of 72.
The `_se` (standard error) features and fractal_dimension_mean are weak
(correlations near 0). The `id` column carries no signal. There are no missing
values to impute, so preprocessing is only the split plus scaling for the models
that need it.

---

## 4. Models

| Model | Settings (base) | Features |
|---|---|---|
| SVM (linear) — the source model | `SVC(kernel="linear")`, C=1.0 (default), **no scaling, exactly as in the source** | Raw 30 features |
| Logistic Regression | `max_iter=1000`, seed 42 | Standardised (StandardScaler fitted on train only) |
| Random Forest | `n_estimators=200`, seed 42 | Raw 30 features |

The split is the source's own: 80/20, `random_state=50`, **no stratification**.
Logistic Regression and Random Forest are additions to the source (which used
SVM only); they use the same split and the same 30 features, so the comparison
is on identical train/test sets.

### Tuning (5-fold CV F1 on the training set, StratifiedKFold, shuffle, seed 42)

| Search | Grid | Best | Best CV F1 |
|---|---|---|---|
| SVM (linear) C | 0.01, 0.1, 1, 10, 100 | **C = 100** | 0.9421 (C=1: 0.9350) |
| Logistic Regression C | 0.01, 0.1, 1, 10, 100 | **C = 0.1** | 0.9607 (C=1: 0.9438) |
| Random Forest max_depth | None, 5, 7, 10, 15 | **max_depth = 5** | 0.9568 (None: 0.9537) |
| Random Forest n_estimators (at depth 5) | 50, 100, 200, 300 | **n_estimators = 200** (tied with 300) | 0.9568 |

Full tuning table: `outputs/tables/tuning_results.csv`.

Tuned models: SVM (linear, C=100), Logistic Regression (C=0.1), Random Forest
(n_estimators=200, max_depth=5).

---

## 5. Results — claimed vs reproduced accuracy

The source file has no stored outputs, so the only claim is the **98% in the
notebook title**. The "Claimed" column below is that title claim, and the
"Reproduced" column is what this project measured by re-running the source's
exact code path (same data file, same split seed 50, same SVM) plus the two
added models (test set n=114, 75 benign / 39 malignant).

| Model | Claimed accuracy (source title) | Reproduced accuracy (this run) | Reproduced precision | Reproduced recall | Reproduced F1 | Reproduced ROC-AUC |
|---|---|---|---|---|---|---|
| SVM (linear) — source model | **0.98** | **0.9825** | 1.0000 | 0.9487 | 0.9737 | 0.9815 |
| Logistic Regression | — (not in source) | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | — (not in source) | **0.9474** | 0.9231 | 0.9231 | 0.9231 | 0.9968 |
| SVM (linear, C=100, tuned) | — | **0.9737** | 1.0000 | 0.9231 | 0.9600 | 0.9791 |
| Logistic Regression (C=0.1, tuned) | — | **0.9912** | 1.0000 | 0.9744 | 0.9870 | 0.9986 |
| Random Forest (depth=5, tuned) | — | **0.9474** | 0.9231 | 0.9231 | 0.9231 | 0.9966 |

Full table: `outputs/tables/model_comparison.csv`. Precision / recall / F1 are
for the malignant (positive) class.

**What this means:** the source's 98% claim is **verified** — the reproduced
SVM accuracy is **0.9825 (98.25%)**, 112 of 114 test cases correct, slightly
above the claimed 98%. Logistic Regression scores a perfect 1.0000 on this
test split (all 114 correct), but that is a single-split result on a famously
near-separable dataset — its 5-fold CV F1 is 0.9438 (Section 6.1), which is the
more honest estimate. Tuning did **not** help on the test set: the tuned SVM
(0.9737) and tuned Logistic Regression (0.9912) are both *worse* than their base
versions, even though they were better in cross-validation — a reminder that a
single test split of 114 cases is noisy. The tuned Random Forest is identical
to the base one on the test set.

**Best test accuracy (1.0000):** Logistic Regression (base).
**Best ROC-AUC (1.0000):** Logistic Regression (base).
**Best F1 (1.0000):** Logistic Regression (base).
**Source model (SVM linear):** accuracy 0.9825, ROC-AUC 0.9815 — the claim holds.

---

## 6. Model validation

### 6.1 5-fold cross-validation (training set, n=455)

StratifiedKFold, 5 splits, shuffle, seed 42. CV uses pipelines (scaler refit
inside each fold for Logistic Regression). Full table: `outputs/tables/cv_table.csv`.

| Model | CV F1 mean ± std | CV F1 scores | CV Accuracy mean | CV Accuracy scores |
|---|---|---|---|---|
| SVM (linear) | 0.9350 ± 0.0208 | 0.9706, 0.9296, 0.9091, 0.9429, 0.9231 | 0.9516 | 0.9780, 0.9451, 0.9341, 0.9560, 0.9451 |
| Logistic Regression | 0.9438 ± 0.0193 | 0.9538, 0.9444, 0.9565, 0.9577, 0.9062 | 0.9582 | 0.9670, 0.9560, 0.9670, 0.9670, 0.9341 |
| Random Forest | 0.9537 ± 0.0109 | 0.9552, 0.9565, 0.9714, 0.9459, 0.9394 | 0.9648 | 0.9670, 0.9670, 0.9780, 0.9560, 0.9560 |

Tuned models, same CV: SVM (C=100) F1 0.9421; Logistic Regression (C=0.1) F1
0.9607; Random Forest (depth=5) F1 0.9568.

**Reading:** in cross-validation Random Forest is the most stable (CV F1 std
0.0109) and the best on average (0.9537), while the test-set winner (Logistic
Regression, 1.0000) is only second in CV (0.9438). The test split was lucky for
Logistic Regression and for the SVM (CV accuracy 0.9516 vs test 0.9825). CV is
the honest estimate: all three models are in the 0.93–0.95 F1 range, not 1.00.

### 6.2 Confusion matrices (test set, n=114; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| SVM (linear) | [[75, 0], [2, 37]] |
| Logistic Regression | [[75, 0], [0, 39]] |
| Random Forest | [[72, 3], [3, 36]] |
| SVM (linear, C=100, tuned) | [[75, 0], [3, 36]] |
| Logistic Regression (C=0.1, tuned) | [[75, 0], [1, 38]] |
| Random Forest (depth=5, tuned) | [[72, 3], [3, 36]] |

Chart: `outputs/figures/confusion_matrices.png`.
The SVM misses 2 of 39 malignant cases (false negatives) and makes no false
positive errors — precision 1.0000. Random Forest makes 3 errors on each side.

### 6.3 ROC-AUC

| Model | ROC-AUC |
|---|---|
| SVM (linear) | 0.9815 |
| Logistic Regression | **1.0000** |
| Random Forest | 0.9968 |
| SVM (linear, C=100, tuned) | 0.9791 |
| Logistic Regression (C=0.1, tuned) | 0.9986 |
| Random Forest (depth=5, tuned) | 0.9966 |

Chart: `outputs/figures/roc_curves.png`. All models are far above chance (0.5).
The SVM's ROC-AUC uses its decision function (the source SVM has no
`predict_proba`); the other two use predicted probabilities.

### 6.4 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| SVM (linear) | Benign | 0.9740 | 1.0000 | 0.9868 | 75 |
| SVM (linear) | Malignant | 1.0000 | 0.9487 | 0.9737 | 39 |
| Logistic Regression | Benign | 1.0000 | 1.0000 | 1.0000 | 75 |
| Logistic Regression | Malignant | 1.0000 | 1.0000 | 1.0000 | 39 |
| Random Forest | Benign | 0.9600 | 0.9600 | 0.9600 | 75 |
| Random Forest | Malignant | 0.9231 | 0.9231 | 0.9231 | 39 |

**Key weakness:** the SVM's malignant recall is 0.9487 — it misses 2 of 39
malignant cases. For a screening tool, a missed malignant case is the costly
error, and the perfect Logistic Regression score on this one split should not
be read as "never misses" (see Section 6.1).

### 6.5 Feature importance and coefficients

Random Forest feature importance (full table: `outputs/tables/feature_importance.csv`):
area_worst 0.1355, perimeter_worst 0.1335, concave points_worst 0.1271,
concave points_mean 0.0963, radius_worst 0.0790, radius_mean 0.0609,
concavity_mean 0.0501, area_mean 0.0414, concavity_worst 0.0394,
perimeter_mean 0.0382. The top 4 are all `_worst` / concave-points features.

Logistic Regression coefficients (by absolute value): texture_worst 1.2465,
radius_se 1.2404, radius_worst 1.0756, area_worst 0.9956,
concave points_mean 0.9912, concave points_worst 0.8908, area_se 0.8771,
symmetry_worst 0.8549, concavity_worst 0.7669, compactness_se −0.7539.
Both methods agree that the `_worst` size features and concave points drive
the prediction; they disagree on texture_worst, which the forest ranks low but
the linear model weights highest (the size features are highly correlated with
each other, so the linear model spreads weight across them).

### 6.6 Learning curve (Random Forest)

Chart: `outputs/figures/learning_curve_rf.png`. Training F1 is 1.0 at every
training size (the forest memorises the training set); validation F1 rises
from 0.876 (36 cases) to 0.954 (364 cases) with a dip in the middle
(0.934 → 0.929 → 0.925 → 0.954). The model is overfitting the training data
but still generalises well, and more data would help only a little.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (30 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Diagnosis bar chart (357 benign vs 212 malignant) |
| `eda08_histograms.png` | Histograms of all 30 features |
| `eda09_boxplots.png` | Boxplots of all 30 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (mean features + target) |
| `eda12_radius_mean_by_diagnosis.png` | radius_mean distribution by diagnosis |
| `eda13_area_mean_by_diagnosis.png` | area_mean distribution by diagnosis |
| `eda14_concave_points_worst_by_diagnosis.png` | concave points_worst distribution by diagnosis |
| `eda15_radius_vs_area.png` | radius_mean vs area_mean, coloured by diagnosis |
| `eda16_perimeter_vs_area_worst.png` | perimeter_worst vs area_worst, coloured by diagnosis |
| `eda17_radius_mean_box.png` | Boxplot, radius_mean by diagnosis |
| `eda18_concave_points_mean_box.png` | Boxplot, concave points_mean by diagnosis |
| `eda20_pairplot.png` | Pair plot (radius_mean, area_mean, concave points_mean, perimeter_mean) |
| `eda21_texture_mean_by_diagnosis.png` | texture_mean distribution by diagnosis |
| `eda22_smoothness_mean_by_diagnosis.png` | smoothness_mean distribution by diagnosis |
| `eda23_compactness_concavity_by_diagnosis.png` | compactness_mean and concavity_mean boxplots by diagnosis |
| `eda24_fractal_dimension_mean_by_diagnosis.png` | fractal_dimension_mean distribution by diagnosis |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with target |
| `eda26_radius_bins.png` | Malignant rate by radius_mean band |
| `eda27_area_bins.png` | Malignant rate by area_mean band |
| `eda28_concave_points_worst_bins.png` | Malignant rate by concave points_worst band |
| `eda29_radius_worst_quartiles.png` | Malignant rate by radius_worst quartile |
| `eda30_id_check.png` | Malignant rate by id quartile |
| `confusion_matrices.png` | Confusion matrices, all 3 base models |
| `roc_curves.png` | ROC curves, all 3 base models |
| `feature_importance.png` | Random Forest feature importance |
| `lr_coefficients.png` | Logistic Regression coefficients |
| `learning_curve_rf.png` | Random Forest learning curve (F1) |
| `tuning_svm_c.png` | SVM C vs CV F1 |
| `tuning_lr_c.png` | Logistic Regression C vs CV F1 |
| `tuning_rf_depth.png` | Random Forest max_depth vs CV F1 |

### Tables — `outputs/tables/` (17 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) of the 30 features |
| `target_distribution.csv` | Diagnosis counts and percentages |
| `missing_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix (30 features + target) |
| `group_means_by_diagnosis.csv` | Mean per feature, by diagnosis, with difference |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with target |
| `eda26_radius_bins.csv` | Case counts and malignant rate by radius_mean band |
| `eda27_area_bins.csv` | Case counts and malignant rate by area_mean band |
| `eda28_concave_points_worst_bins.csv` | Case counts and malignant rate by concave points_worst band |
| `eda29_radius_worst_quartiles.csv` | Case counts and malignant rate by radius_worst quartile |
| `eda30_id_check.csv` | Case counts and malignant rate by id quartile |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — 6 models (base + tuned) |
| `cv_table.csv` | 5-fold CV F1 and accuracy, base models |
| `classification_report.csv` | Precision, recall, F1 per class, base models |
| `feature_importance.csv` | Random Forest feature importance |
| `tuning_results.csv` | All tuning grid results (CV F1 mean) |

### Other files in this folder

| File | Content |
|---|---|
| `breast-cancer-wisconsin-97.ipynb` | **The new notebook** — 46 code cells, 0 markdown cells, executed, no errors |
| `breast-cancer-prediction-using-svm-98-accuracy.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/02-breast-cancer/` for audit only |
| `data/data.csv` | The dataset (569 rows, Kaggle `uciml/breast-cancer-wisconsin-data`) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The source claim lives only in the title.** The downloaded source file has
   no stored outputs, so the 98% cannot be checked from the file itself — it
   was checked by re-running the source's exact code path, which gave 0.9825.
2. **A perfect test score is a single-split result.** Logistic Regression's
   1.0000 comes from one test split of 114 cases; its 5-fold CV F1 is 0.9438.
   The honest estimate for every model is the CV range 0.93–0.95 F1, not 1.00.
3. **Tuning did not transfer to the test set.** The CV-best settings (SVM C=100,
   LR C=0.1) scored worse on the test set than the base settings — the test set
   is small and the differences are within noise.
4. **Small, old, single-source dataset.** 569 cases from one Wisconsin hospital
   study (1995). Results do not generalise to other populations, scanners or
   modern clinical data, and the features are hand-computed from digitised
   images, not raw images.
5. **Highly correlated features.** radius, perimeter and area (mean and worst)
   correlate with each other at 0.9+, so feature importance and linear
   coefficients split weight arbitrarily between them — do not read them as
   "this one feature causes the diagnosis".
6. **No calibration, no threshold tuning, no external test set.** The 0.5
   decision threshold was not tuned, and no separate hospital or population
   was used to check the model.
7. **Not a medical device.** This is a learning / portfolio notebook. It must
   not be used to diagnose breast cancer or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 02-breast-cancer-wisconsin-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  breast-cancer-wisconsin-97.ipynb \
  --output breast-cancer-wisconsin-97.ipynb \
  --ExecutePreprocessor.timeout=900
```

The notebook reads `data/data.csv` if present; if the file is missing it
rebuilds the same data from `sklearn.datasets.load_breast_cancer()` (same 569
cases, same 30 features, M = malignant) and saves it to `data/data.csv`.
Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about 25 minutes on a loaded VM (mostly the Random Forest
cross-validation grids); the pair plot and tuning grids dominate the time.

---

## 10. License / attribution

- **Source notebook** (shravanraikar, Kaggle, published 2021-05-31):
  Apache License 2.0. Source: https://www.kaggle.com/code/shravanraikar/breast-cancer-prediction-using-svm-98-accuracy
- **Dataset:** Breast Cancer Wisconsin (Diagnostic) Data Set, Kaggle
  `uciml/breast-cancer-wisconsin-data`, CC-BY-NC-SA-4.0.
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (shravanraikar) and link the source notebook above.
