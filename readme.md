# Explainable ML for 30-Day Hospital Readmission Prediction

Leakage-free evaluation and SHAP explanation-stability audit on the UCI Diabetes 130-US Hospitals dataset (101,766 raw encounters -> 69,973 deduplicated patients; 8.97% 30-day readmission rate).

## Dataset & Source
- **Source archive:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip` (UCI Diabetes 130-US Hospitals dataset, 1999-2008; raw data files are excluded from this repository).
- **Cohort construction:** First encounter per patient (`patient_nbr`), excluding expired and hospice discharges (`discharge_disposition_id` in `11, 13, 14, 19, 20, 21`), leaving 69,973 patients (55,978 train / 13,995 test, stratified 80/20).
- **Features:** 18 candidate discharge-available predictors (9 numeric including `total_prior_visits`, 9 categorical including `diag_1_group`), expanding to 72 columns after train-only imputation, scaling, and one-hot encoding.

## Key Takeaways
- **Imbalance vs. accuracy:** Unweighted models hit ~91% accuracy (matching the 91.03% majority baseline) with only 0.24% recall.
- **Class weighting vs. SMOTE:** Class weighting lifts recall to 47.33%-55.86% across models; SMOTE gave no gain for Logistic Regression and dropped LightGBM recall to 0.0096.
- **Model parity:** Class-weighted Logistic Regression (ROC-AUC 0.645), XGBoost (0.649), and LightGBM (0.649) have overlapping 95% bootstrap confidence intervals (200 resamples).
- **Representation matters for XAI:** Aggregating one-hot columns to original clinical variables raises Top-10 Jaccard overlap to 0.6667-1.0000 (1.0000 between Random Forest and LightGBM).
- **Local audit finding:** On the highest-scored test patient (88.4% uncalibrated model score), `discharge_disposition_id_15` (31 training rows) contributed +1.1 log-odds, highlighting rare-category sensitivity.

## Model & Imbalance Benchmark (Threshold = 0.50)
Raw export: [results/model_comparison_results.xls](results/model_comparison_results.xls)

| Model | Imbalance Strategy | Accuracy | ROC-AUC | PR-AUC | Recall | Precision | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Unweighted (Baseline) | 0.9100 | 0.6443 | 0.1704 | 0.0024 | 0.2727 | 0.0047 |
| LightGBM | Unweighted (Baseline) | 0.9103 | 0.6492 | 0.1825 | 0.0024 | 0.5000 | 0.0048 |
| Logistic Regression | Class Weighted | 0.6718 | 0.6452 | 0.1686 | 0.5251 | 0.1415 | 0.2230 |
| Decision Tree | Class Weighted | 0.6151 | 0.6277 | 0.1506 | 0.5586 | 0.1267 | 0.2065 |
| Random Forest | Class Weighted | 0.7104 | 0.6413 | 0.1575 | 0.4733 | 0.1490 | 0.2267 |
| XGBoost | Class Weighted | 0.6499 | 0.6497 | 0.1780 | 0.5562 | 0.1385 | 0.2217 |
| LightGBM | Class Weighted | 0.6507 | 0.6486 | 0.1774 | 0.5514 | 0.1379 | 0.2207 |
| Logistic Regression | SMOTE Resampling | 0.6453 | 0.6327 | 0.1630 | 0.5347 | 0.1328 | 0.2128 |
| LightGBM | SMOTE Resampling | 0.9092 | 0.6189 | 0.1405 | 0.0096 | 0.3000 | 0.0185 |

## Bootstrap 95% Confidence Intervals (200 Resamples)
| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) |
| :--- | :---: | :---: |
| Logistic Regression | 0.645 [0.629, 0.661] | 0.169 [0.153, 0.184] |
| Decision Tree | 0.628 [0.611, 0.645] | 0.152 [0.140, 0.166] |
| Random Forest | 0.640 [0.625, 0.655] | 0.159 [0.146, 0.172] |
| XGBoost | 0.649 [0.634, 0.664] | 0.179 [0.160, 0.197] |
| LightGBM | 0.649 [0.633, 0.667] | 0.179 [0.163, 0.202] |

## Cross-Model SHAP Stability
Raw export: [results/shap_stability_results.xls](results/shap_stability_results.xls)

| Model Pair | Spearman (one-hot, all) | Top-10 Jaccard (one-hot) | Spearman (original features) | Top-5 Jaccard (original) | Top-10 Jaccard (original) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression vs. LightGBM | 0.7900 | 0.2500 | 0.8101 | 0.6667 | 0.6667 |
| Random Forest vs. LightGBM | 0.8876 | 0.6667 | 0.8803 | 0.4286 | 1.0000 |
| Logistic Regression vs. Random Forest | 0.8294 | 0.3333 | 0.6863 | 0.4286 | 0.6667 |

## Visual Outputs

[EDA Class Imbalance & Prior Visits](assets/fig1_eda_imbalance.png)
![EDA Class Imbalance & Prior Visits](assets/fig1_eda_imbalance.png)

[ROC and PR Curves](assets/fig2_roc_pr_curves.png)
![ROC and PR Curves](assets/fig2_roc_pr_curves.png)

[Global SHAP Summary](assets/fig3_shap_global_summary.png)
![Global SHAP Summary](assets/fig3_shap_global_summary.png)

[Individual Patient SHAP Waterfall](assets/fig4_shap_patient_waterfall.png)
![Individual Patient SHAP Waterfall](assets/fig4_shap_patient_waterfall.png)

## Reproduction
1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/kherahimanshu255/hospital-readmission-shap-audit.git
   cd hospital-readmission-shap-audit
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Obtain the dataset:
   - Download `dataset_diabetes.zip` from `https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip` and place `diabetic_data.csv` in your working directory, or allow the notebook to download and cache it on first run (subject to network access).
4. Execute the notebook from the repository root (or adjust output paths if running inside `notebooks/`):
   ```bash
   jupyter notebook notebooks/hospital-readmission-shap-audit.ipynb
   ```
   - Fixed seed: `42` across split, preprocessing, imbalance handling, models, and bootstrap resampling (200 test-set resamples).
   - SHAP analysis samples the first 1,000 test rows (`TreeExplainer` for tree models, `LinearExplainer` for Logistic Regression).

## Future Scope
- Add probability calibration (Platt scaling / isotonic regression) and validation-set threshold tuning tied to follow-up capacity.
- Group rare discharge disposition codes and evaluate categorical-aware resampling such as SMOTENC.
- Expand evaluation with stratified cross-validation, hyperparameter tuning, and subgroup fairness audits.
- Package a FastAPI/web scoring service and interactive risk-audit dashboard for internal workflow testing.

## Repository Layout
```text
hospital-readmission-shap-audit/
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- assets/
|   |-- fig1_eda_imbalance.png
|   |-- fig2_roc_pr_curves.png
|   |-- fig3_shap_global_summary.png
|   `-- fig4_shap_patient_waterfall.png
|-- notebooks/
|   `-- hospital-readmission-shap-audit.ipynb
`-- results/
    |-- model_comparison_results.xls
    `-- shap_stability_results.xls
```