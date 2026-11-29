# Breast Cancer Prediction — Wisconsin Diagnostic Dataset

Repo 02 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation. The notebook itself is **code cells only (0
markdown cells)** — all explanation lives in `REPORT.md`.

The source baseline is kept exactly: same data file, same 30 features, same
80/20 split (`random_state=50`, no stratification, as in the source) and the
same SVM (`kernel="linear"`, no scaling). Only the variable names and code
structure are new, 30 EDA cells were added, and Logistic Regression and Random
Forest were added alongside the source's SVM for comparison.

- **Source notebook:** https://www.kaggle.com/code/shravanraikar/breast-cancer-prediction-using-svm-98-accuracy
- **Source author:** shravanraikar — published 2021-05-31 — License: Apache 2.0
- **Dataset:** Breast Cancer Wisconsin (Diagnostic) — 569 rows, 30 features, target `diagnosis` (M = malignant 212, B = benign 357); Kaggle `uciml/breast-cancer-wisconsin-data`, CC-BY-NC-SA-4.0
- **Notebook:** `breast-cancer-wisconsin-97.ipynb` (46 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=114, seed 50 split)

The source claims **98% accuracy** in its notebook title (the downloaded
source file has no stored outputs). Re-running the source's exact code path
gives **SVM accuracy 0.9825 — the claim is verified**, slightly exceeded.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM (linear) — source model | 0.9825 | 1.0000 | 0.9487 | 0.9737 | 0.9815 |
| Logistic Regression | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 0.9474 | 0.9231 | 0.9231 | 0.9231 | 0.9968 |
| SVM (linear, C=100, tuned) | 0.9737 | 1.0000 | 0.9231 | 0.9600 | 0.9791 |
| Logistic Regression (C=0.1, tuned) | 0.9912 | 1.0000 | 0.9744 | 0.9870 | 0.9986 |
| Random Forest (depth=5, tuned) | 0.9474 | 0.9231 | 0.9231 | 0.9231 | 0.9966 |

Precision / recall / F1 are for the malignant class. The perfect Logistic
Regression test score is a single-split result — its 5-fold CV F1 is 0.9438,
and Random Forest leads CV at 0.9537. Tuning did not help on the test set.
Strongest features: concave points_worst, perimeter_worst, radius_worst.

## Graphs

![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)

![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)

![Confusion matrices](outputs/figures/confusion_matrices.png)

![ROC curves](outputs/figures/roc_curves.png)

![Random Forest feature importance](outputs/figures/feature_importance.png)

## What's inside

- `breast-cancer-wisconsin-97.ipynb` — clean notebook: 30 EDA cells (EDA 1–EDA 30, code only),
  preprocessing, 3 models + tuning, validation (CV, confusion matrices, ROC, classification reports, learning curve)
- `data/data.csv` — dataset (569 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 17 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 02-breast-cancer-wisconsin-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  breast-cancer-wisconsin-97.ipynb \
  --output breast-cancer-wisconsin-97.ipynb \
  --ExecutePreprocessor.timeout=900
```

Runs in about 25 minutes on a loaded VM (Random Forest CV grids dominate) and
regenerates `outputs/figures/` and `outputs/tables/`. If `data/data.csv` is
missing, the notebook rebuilds it from `sklearn.datasets.load_breast_cancer()`.

## License / attribution

Source notebook by shravanraikar, Apache 2.0:
https://www.kaggle.com/code/shravanraikar/breast-cancer-prediction-using-svm-98-accuracy

Dataset: Breast Cancer Wisconsin (Diagnostic), CC-BY-NC-SA-4.0.

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
