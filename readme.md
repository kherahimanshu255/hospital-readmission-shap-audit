# Explainable ML for 30-Day Hospital Readmission Prediction

**Do SHAP explanations agree across models that perform similarly?** This project audits this on the UCI Diabetes 130-US Hospitals data.

**Answer: only partly.** Agreement is higher after combining one-hot columns into original variables, but the top five features still differ (Jaccard 0.43–0.67). Predictive performance is modest (best ROC-AUC 0.65), so this is a research audit, not a clinical tool.

## Key Takeaways
- **Accuracy misleads:** unweighted models reach ~91% accuracy (majority baseline 91.03%) with only 0.24% recall.
- **Class weighting:** recall rises to 47–56% at a threshold of 0.50, with precision of 13–15%.
- **SMOTE:** for Logistic Regression, recall was slightly higher than with class weighting (0.535 vs. 0.525) but ROC-AUC was lower (0.633 vs. 0.645). For LightGBM, recall was only 0.0096.
- **Model parity:** class-weighted Logistic Regression, XGBoost and LightGBM have overlapping 95% confidence intervals.
- **Rare categories:** for the highest-scored test patient (88.4%, uncalibrated), `discharge_disposition_id_15` (31 training rows) contributed +1.1 log-odds.

## Data and Method
- **Source:** [UCI Diabetes 130-US Hospitals, 1999–2008](https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip). Raw data is not included.
- **Cohort:** 101,766 encounters → 69,973 patients, keeping each patient's first encounter and then excluding expired/hospice discharges (IDs 11, 13, 14, 19, 20, 21). 30-day readmission rate: 8.97%.
- **Split:** stratified 80/20 (55,978 train / 13,995 test).
- **Features:** 18 predictors (9 numeric, 9 categorical), expanding to 72 columns. Imputation, scaling, encoding and SMOTE are fitted on training data only.
- **SHAP:** first 1,000 test rows (`LinearExplainer` for Logistic Regression, `TreeExplainer` for trees).

## Results

| Model | Strategy | Accuracy | ROC-AUC | PR-AUC | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Unweighted | 0.9100 | 0.6443 | 0.1704 | 0.0024 | 0.2727 | 0.0047 |
| LightGBM | Unweighted | 0.9103 | 0.6492 | 0.1825 | 0.0024 | 0.5000 | 0.0048 |
| Logistic Regression | Class weighted | 0.6718 | 0.6452 | 0.1686 | 0.5251 | 0.1415 | 0.2230 |
| Decision Tree | Class weighted | 0.6151 | 0.6277 | 0.1506 | 0.5586 | 0.1267 | 0.2065 |
| Random Forest | Class weighted | 0.7104 | 0.6413 | 0.1575 | 0.4733 | 0.1490 | 0.2267 |
| XGBoost | Class weighted | 0.6499 | 0.6497 | 0.1780 | 0.5562 | 0.1385 | 0.2217 |
| LightGBM | Class weighted | 0.6507 | 0.6486 | 0.1774 | 0.5514 | 0.1379 | 0.2207 |
| Logistic Regression | SMOTE | 0.6453 | 0.6327 | 0.1630 | 0.5347 | 0.1328 | 0.2128 |
| LightGBM | SMOTE | 0.9092 | 0.6189 | 0.1405 | 0.0096 | 0.3000 | 0.0185 |

### Bootstrap 95% CIs (200 test-set resamples, class-weighted)
| Model | ROC-AUC | PR-AUC (baseline 0.090) |
| :--- | :---: | :---: |
| Logistic Regression | 0.645 [0.629, 0.661] | 0.169 [0.153, 0.184] |
| Decision Tree | 0.628 [0.611, 0.645] | 0.152 [0.140, 0.166] |
| Random Forest | 0.640 [0.625, 0.655] | 0.159 [0.146, 0.172] |
| XGBoost | 0.649 [0.634, 0.664] | 0.179 [0.160, 0.197] |
| LightGBM | 0.649 [0.633, 0.667] | 0.179 [0.163, 0.202] |

### Cross-Model SHAP Stability
| Model Pair | Spearman (one-hot) | Top-10 Jaccard (one-hot) | Spearman (original) | Top-5 Jaccard (original) | Top-10 Jaccard (original) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LR vs. LightGBM | 0.790 | 0.250 | 0.810 | 0.667 | 0.667 |
| RF vs. LightGBM | 0.888 | 0.667 | 0.880 | 0.429 | 1.000 |
| LR vs. RF | 0.829 | 0.333 | 0.686 | 0.429 | 0.667 |

**Reading note:** Top-10 overlap is not directly comparable across the two representations. Random rankings would score about 0.07 with 72 columns but about 0.38 with 18 features.

Raw results: [model comparison](results/model_comparison_results.csv), [confidence intervals](results/bootstrap_ci_results.csv), [SHAP stability](results/shap_stability_results.csv)

## Figures
![EDA: class imbalance and prior visits](assets/fig1_eda_imbalance.png)
![ROC and precision-recall curves](assets/fig2_roc_pr_curves.png)
![Global SHAP summary](assets/fig3_shap_global_summary.png)
![Individual patient SHAP waterfall](assets/fig4_shap_patient_waterfall.png)

## Reproduction
```bash
git clone https://github.com/kherahimanshu255/hospital-readmission-shap-audit.git
cd hospital-readmission-shap-audit
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/hospital-readmission-shap-audit.ipynb
```
The notebook downloads the data on first run. To do it manually, place `diabetic_data.csv` in `notebooks/`. Outputs are saved to the notebook's working directory. Random seed: 42.

## Limitations
- No external or temporal validation; data is from 1999–2008.
- Risk scores are not calibrated probabilities.
- No hyperparameter tuning or subgroup fairness audit.
- SHAP describes model behaviour, not causes of readmission.

## Future Scope
- Probability calibration and validation-set threshold tuning.
- Grouping rare discharge codes; trying SMOTENC.
- Stratified cross-validation, tuning and fairness audits.
- A scoring service and audit dashboard for workflow testing.

## Repository Layout
```text
├── assets/       # figures
├── notebooks/    # analysis notebook
├── results/      # CSV exports
├── requirements.txt
└── README.md
```
