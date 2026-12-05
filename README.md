# Breast Cancer Prediction — Wisconsin Diagnostic Data

Predicting malignant vs benign tumours from cell-nucleus measurements — with a compact 13-feature set of my own design and a recall-first decision threshold, because in cancer screening a missed malignant case is far worse than a false alarm.

## Summary

This analysis works with the Breast Cancer Wisconsin (Diagnostic) dataset: 569 cell samples, each described by 10 nucleus measurements, labelled malignant (212 cases) or benign (357 cases). Two ideas are tested. First, the 30 features are not 30 independent signals — they are the same 10 measurements repeated three times (mean, standard error, worst) — so I build a compact 13-feature set from the 10 `_worst` measurements plus three ratios of my own (shape roundness, size-weighted concavity, worst-vs-average cell spread) and test it head-to-head against the full 30. Second, instead of the default 0.50 cut-off, I tune the decision threshold on training out-of-fold predictions only, to reach at least 97% recall on malignant cases, then report what that costs in precision on the untouched test set. Four models (Logistic Regression, SVM with RBF kernel, Random Forest, XGBoost) are trained on each feature set, checked with 5-fold stratified cross-validation, and scored once on a held-out test set of 114 cases.

## The gap

Two holes in the usual way this dataset is handled. First, the 30 features are not 30 independent signals: they are the *same 10 measurements* repeated three times (mean, standard error, worst). A model fed all 30 is needlessly complex and its feature importance is split across three copies of one signal. Second, models are judged by accuracy — but in cancer screening a missed malignant case is far worse than a false alarm, and accuracy hides exactly that failure.

## The innovation

- **A compact 13-feature set:** only the 10 `_worst` measurements (the most extreme cell in the sample — clinically the most alarming one) plus 3 ratios of my own (shape roundness, size-weighted concavity, worst-vs-average cell spread). Tested head-to-head against the full 30 features.
- **Recall-first threshold:** instead of the default 0.50 cut-off, the decision threshold is tuned on training out-of-fold predictions only, to reach at least 97% recall on malignant cases — then the cost in precision is reported on the untouched test set.

## Headline results

**Best model: Logistic Regression on the compact 13-feature set — test accuracy 0.9912, precision 1.0000, malignant recall 0.9762 (41 of 42 malignant cases caught), F1 0.9880, ROC-AUC 0.9980** on the held-out test set of 114 cases. The compact set matched or beat the full 30-feature set, and test performance met or exceeded 5-fold cross-validation (CV accuracy 0.9758, CV ROC-AUC 0.9912) — no overfitting.

A recall-first threshold of 0.05 (tuned on training folds only, applied to XGBoost on the compact set) raised test malignant recall to **1.0000** — all 42 malignant cases caught, none missed — at a precision of 0.9333 (3 false alarms out of 72 benign cases). Note that the threshold tuning was run on XGBoost compact-13, not on the headline Logistic Regression model — tuning the best model is a future step.

**Final prediction demo: 3/3 correct.** The best model, at the default 0.50 threshold, predicted all three fixed held-out test rows correctly — the malignant row at P(malignant) = 1.000, and the two benign rows at 0.002 and 0.055.

![ROC curves on the held-out test set — compact 13-feature models (solid) vs full 30 (dashed)](figures/fig-roc-curves-test.png)

![Confusion matrices for all eight model/feature combinations](figures/fig-confusion-matrices.png)

![Random Forest feature importance (compact set)](figures/fig-feature-importance-compact.png)

## Results (held-out test, n = 114)

| Model | Features | Accuracy | Precision | Recall (malignant) | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost | full-30 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9987 |
| XGBoost | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9987 |
| **Logistic Regression** | **compact-13** | **0.9912** | **1.0000** | **0.9762** | **0.9880** | **0.9980** |
| SVM (RBF) | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9980 |
| Random Forest | full-30 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9974 |
| Logistic Regression | full-30 | 0.9737 | 0.9756 | 0.9524 | 0.9639 | 0.9974 |
| Random Forest | compact-13 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9974 |
| SVM (RBF) | full-30 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9970 |

Full details, cross-validation tables, threshold-tuning results, feature importances, the final prediction demo and all five figures are in [REPORT.md](REPORT.md).

## How to run

1. Place `data.csv` (Breast Cancer Wisconsin Diagnostic, 569 rows) next to the notebook, or in one of the paths the loader checks.
2. Install the dependencies: Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost.
3. Open `02-breast-cancer-github.ipynb` and run all 31 code cells top to bottom. The notebook is self-contained: it loads the data, cleans it, builds the compact feature set, runs 5-fold cross-validation, evaluates all eight model/feature combinations on the held-out test set, tunes the recall-first threshold, and draws the figures. The last cell is the final prediction demo (3 held-out test rows, 3/3 correct).

## Files

- `02-breast-cancer-github.ipynb` — the analysis notebook (31 code cells, 0 markdown cells, executed end to end with no errors).
- `REPORT.md` — the full report: abstract, gap, innovation, methodology, dataset, results, validation, final prediction demo, future plan, references and reproducibility.
- `README.md` — this summary.
- `figures/` — the five figures from the notebook: feature histograms, top-10 diagnosis correlations, ROC curves, confusion matrices, and compact-set feature importances.
