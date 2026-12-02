# Disease Prediction from Medical Data (Diabetes)

**Machine Learning Project**

## Problem
Early detection of diabetes allows earlier treatment and lifestyle changes.
This project builds classification models that predict whether a patient has
**diabetes** from routine medical measurements such as glucose level, blood
pressure, BMI and age.

## Dataset
**Pima Indians Diabetes Dataset**

- 768 patients, 8 medical features + target
- Features: Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin,
  BMI, Diabetes Pedigree Function, Age
- Target: `1 = diabetes (268 patients)`, `0 = no diabetes (500 patients)`
- Source: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
- The script downloads the data on first run and caches it at
  `data/pima_diabetes.csv`, so later runs work offline.
- **Data cleaning note:** a value of 0 is physiologically impossible for
  Glucose, Blood Pressure, Skin Thickness, Insulin and BMI, so those zeros
  are treated as missing values and imputed with the median.

## Approach
- Missing-value imputation (median) + standard scaling
- Train / test split: 80 / 20, stratified, `random_state=42`

## Models Used
1. **Logistic Regression** (`max_iter=1000`)
2. **Random Forest Classifier** (300 trees)
3. **Support Vector Machine (SVM)** — RBF kernel

## Results (actual test-set results from running `disease_prediction.py`)
*Precision / recall / F1 below are for the positive class = "diabetes".*

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.7078 | 0.6000 | 0.5000 | 0.5455 |
| **Random Forest** | **0.7403** | **0.6591** | 0.5370 | 0.5918 |
| **SVM** | **0.7403** | 0.6522 | **0.5556** | **0.6000** |

**Conclusion:** Random Forest and SVM tied on accuracy (**74.03%**), with SVM
slightly ahead on F1-score (**0.6000**) and recall. Recall for the diabetes
class is the main weakness of all three models (0.50–0.56) — a known
characteristic of this dataset — which matters clinically, because a missed
diabetic patient costs more than a false alarm.

Full metrics: [`outputs/metrics.json`](outputs/metrics.json)

## Output Plots
- Model comparison: `outputs/model_comparison.png`
- Feature distributions by outcome: `outputs/feature_distributions.png`
- Confusion matrices: `outputs/confusion_matrix_logistic_regression.png`,
  `outputs/confusion_matrix_random_forest.png`, `outputs/confusion_matrix_svm.png`

![Model comparison](outputs/model_comparison.png)
![Feature distributions](outputs/feature_distributions.png)

## How to Run
```bash
pip install -r requirements.txt
python disease_prediction.py
```
Results are printed in the terminal and saved to `outputs/` (plots + `metrics.json`).

## Interpreting the output

- First run prints `Downloading Pima Indians Diabetes dataset...` (plus the source URL) and `Saved cached copy to <path>/data/pima_diabetes.csv`; later runs print `Loading cached dataset: ...` instead and work offline.
- The next lines report `Dataset shape: (768, 9)` and `Outcome distribution: {0: 500, 1: 268}  (1 = diabetes)`.
- Each model prints a `--- <Model> ---` block with its full classification report (precision, recall and F1 for both "No diabetes" and "Diabetes"); the Results table above quotes the diabetes class only.
- The run ends with a `=== Summary ===` table comparing all three models, and `Plots and metrics saved in: outputs/`.
- The confusion-matrix plots read rows = actual outcome, columns = predicted outcome (labels "No diabetes" / "Diabetes"); `outputs/metrics.json` holds only each model's accuracy, precision, recall and F1-score — the per-class report is terminal output only.
- `outputs/model_comparison.png` is a grouped bar chart — one group per
  model, four bars each (accuracy, precision, recall and F1, all on a 0–1
  scale; all but accuracy are for the diabetes class). Read it left to
  right: Logistic Regression is shortest on every bar, while Random Forest
  and SVM are near-identical (accuracy tied at 0.7403), with SVM's F1 bar a
  touch taller (0.6000 vs 0.5918). The short recall bars (0.50–0.56 for all
  three models) are the chart's main story — the same recall weakness the
  Results table notes.
- `outputs/feature_distributions.png` is 8 histograms in a 2 × 4 grid, one per
  feature with 25 bins, with the two outcomes overlaid in different colours —
  read each panel by comparing where the two colours separate (that feature
  carries signal) versus where they overlap (it carries little). The
  physiologically impossible zeros in Glucose, Blood Pressure, Skin Thickness, 
  Insulin and BMI are dropped before plotting, the same cleaning as training,
  so no zero-spike distorts the shapes. The clearest shift is Glucose
  (mean ≈ 111 for no diabetes vs ≈ 142 for diabetes); BMI is also higher on
  average (≈ 31 vs ≈ 35).

## Project Structure
```
DiseasePrediction/
├── disease_prediction.py
├── requirements.txt
├── README.md
├── data/
│   └── pima_diabetes.csv        (cached after first run)
└── outputs/
    ├── metrics.json
    ├── model_comparison.png
    ├── feature_distributions.png
    ├── confusion_matrix_logistic_regression.png
    ├── confusion_matrix_random_forest.png
    └── confusion_matrix_svm.png
```

> ⚠️ Educational project only — not a medical diagnostic tool.

---
**Author: Muhammad Abdul Rafay — ML Intern**
