# Student Academic Performance & Risk Analysis

**AIE323 · Data Mining · Final Project (Project 3) · Alamein International University**

An end-to-end data mining application that predicts a student's final grade (`G3`, 0-20) and academic risk level from the UCI *Student Performance* dataset, and serves the trained models through an interactive Streamlit app.

| | |
| --- | --- |
| **Live app** | `<ADD PUBLIC STREAMLIT URL HERE>` |
| **Demo video (3-5 min)** | `<ADD VIDEO LINK HERE>` |
| **PDF report** | `<ADD REPORT LINK HERE>` |
| **Presentation** | `<ADD SLIDES LINK HERE>` |

---

## 1. Project overview

- **Dataset:** UCI Student Performance (Cortez & Silva, 2008), Portuguese-course file `student-por.csv`: 649 students, 33 attributes, no missing values or duplicates.
- **Targets:** `G3` (regression), `Risk_Category` (High 0-9 / Medium 10-13 / Low 14-20, 3-class), and `at_risk_fail` (G3 < 10, binary).
- **Key design decision, leakage control:** `G1` and `G2` are almost the same measurement as `G3` (r = 0.83 and 0.92), so every task is built on two parallel tracks:
  - **Track A, early warning:** no term grades. Answers "who may struggle before the first test?"
  - **Track B, mid-term:** Track A features plus `G1`, `G2` and grade-derived features. Answers "what will the final result be after two periods?"
- **Evaluation protocol:** stratified 80/20 split (519 train / 130 hold-out, seed 42) done **before** any fitting; the hold-out set is used once, after all decisions were made.

## 2. Main results (hold-out, n = 130)

| Task | Track A (early) | Track B (mid-term) |
| --- | --- | --- |
| 3-class risk: macro-F1 / High-Risk recall / ROC-AUC | 0.43 / 0.25 / 0.68 (Hist. Gradient Boosting) | 0.78 / 0.75 / 0.95 (Logistic Regression) |
| Fail flag (G3 < 10): recall / false-alarm rate / PR-AUC | 0.50 / 0.19 / 0.37 | 0.90 / 0.10 / 0.88 (Random Forest) |
| Grade regression: MAE / RMSE / R² | 2.06 / 3.08 / 0.20 | 0.76 / 1.23 / 0.87 |
| Mean-grade baseline: MAE / RMSE | 2.43 / 3.44 | 2.43 / 3.44 |
| Student groups (K-Means, k = 3) | Silhouette 0.234 (selected features) | Largest G3 separation η² = 0.40 train / 0.29 hold-out |

**Headline findings**
1. Once mid-term grades exist, risk is predicted well and all errors are one level off.
2. Before any grade exists, prediction is only weakly better than chance and is presented as rough screening.
3. Class weighting finds far more at-risk students at almost no macro-F1 cost.
4. Model choice matters much less than the information available.

Full details, confidence intervals and caveats are in the PDF report and in [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

## 3. Repository structure

```
.
├── README.md
├── requirements.txt                       # shared environment (all members)
├── LIMITATIONS_AND_FUTURE_WORK.md
├── 00_START_HERE_GUIDE.md
├── Member1_EDA/                           # Data understanding + 12 EDA plots
│   └── 01_Member1_Data_Understanding_EDA.ipynb
├── Member2_Preprocessing/                 # split, outliers, encoding, scaling,
│   ├── 02_Member2_Preprocessing_Feature_Engineering.ipynb   # feature engineering/selection
│   └── processed/                         # train/test matrices + fitted preprocessors
├── Member3_Classification/                # 3-class risk + binary fail models
│   ├── 03_Member3_Classification.ipynb    # imbalance, tuning, error analysis
│   └── models/
├── Member4_Regression/                    # final-grade regression + diagnostics
│   ├── AIE323-Final-Grade-Regression.ipynb
│   └── regression_results/
├── Member5_Clustering_FeatureSelection/   # K-Means / Ward / GMM / DBSCAN groups
│   ├── AIE323-Clustering-Feature-Selection.ipynb
│   └── clustering_fs_results/
└── Member6_Deployment/                    # Streamlit app + saved models
    ├── app.py
    ├── inference.py
    ├── models/
    └── data/
```

| Member | Folder | Responsibility |
| --- | --- | --- |
| 1 | `Member1_EDA/` | Dataset understanding, 12 visualizations with written interpretations |
| 2 | `Member2_Preprocessing/` | Stratified split, outliers, encoding, scaling, feature engineering, comparison of 7 feature selection/reduction methods |
| 3 | `Member3_Classification/` | 6 classifiers + baselines + ensemble, imbalance handling, tuning, error analysis |
| 4 | `Member4_Regression/` | Regression models, G2 pass-through benchmark, permutation importance |
| 5 | `Member5_Clustering_FeatureSelection/` | Student behaviour groups, cluster stability, feature selection |
| 6 | `Member6_Deployment/` | Streamlit app and inference pipeline |

## 4. Setup (Python 3.11+)

```bash
git clone https://github.com/AliElrabany/data-mining-project.git
cd data-mining-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `scikit-learn` must stay pinned to **1.9.1**, otherwise the saved `.joblib` models cannot be loaded.
> `imbalanced-learn` is needed only to reproduce the SMOTE comparison in Member 3.

## 5. Run the app locally

```bash
streamlit run Member6_Deployment/app.py
```

The app loads the **real trained models** (risk, fail flag, regression, clustering) and the same fitted preprocessors used in training, so inference matches training. Nothing is hard-coded.

| Tab | What it does |
| --- | --- |
| **One student** | Form with validated inputs; choose Track A or B; returns risk class and probabilities, fail probability, predicted grade, student group, and a chart showing how each answer shifts the predicted probability |
| **Upload CSV** | Batch scoring with clear error messages for missing columns or invalid values; results table, risk histogram and CSV download |
| **Data overview** | Interactive G3 distribution by risk class and by a chosen factor |
| **Student groups** | Average profile and risk mix of each cluster |
| **Model quality** | Hold-out metrics of the classification and regression models for both tracks |

**CSV format for batch scoring:** semicolon- or comma-separated file with the original dataset columns (see `Member6_Deployment/data/student-por.csv`). Track B additionally needs `G1` and `G2`.

## 6. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. On <https://share.streamlit.io> choose **New app**.
3. Select the repository and branch, and set **Main file path** to `Member6_Deployment/app.py`.
4. Choose Python 3.12 and deploy. The app uses `Member6_Deployment/requirements.txt`.
5. Paste the public URL at the top of this README.

## 7. Reproduce the experiments

Each `MemberN_*` folder contains its own copy of `student-por.csv` and runs stand-alone. Run the notebooks in order **1 → 2 → 3** (Member 3 reads the `processed/` files produced by Member 2). Members 4 and 5 also provide scripts (`aie323_regression.py`, `aie323_clustering_feature_selection.py`). All experiments use seed 42 and reproduce the published numbers.

## 7b. Bonus: smart assistant and what-if analysis

The app has two extra tabs. **Smart assistant** answers natural-language questions from the project's data, saved results and models and shows the evidence behind each answer. **What-if analysis** lets the user change a student's inputs and re-runs the real models with original-vs-modified charts. Details: `Member6_Deployment/README.md`. Verified demo (3+ questions and 3+ scenarios): `Member6_Deployment/BONUS_RESULTS.md`, reproduced by `python Member6_Deployment/bonus_demo.py`.

## 8. Limitations (summary)

- Small hold-out set (130 students, only 20 High Risk): wide confidence intervals.
- Early-warning Track A is weak and must be used as rough screening only.
- Cross-validation is somewhat optimistic (selection and tuning not fully nested).
- `absences` is an undated yearly total and may contain post-prediction information.
- Probabilities are not calibrated; no input logging or drift monitoring in the app.

Seven prioritized improvements, each with rationale, implementation plan and the experiment that would validate it, are in [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

## 9. Important notice

Risk estimates are statistical associations learned from one observational dataset. They are **not definitive judgments** about any student and must not be used as the sole basis for any decision.

## 10. Reference

P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance", 2008. UCI Machine Learning Repository, dataset 320.
