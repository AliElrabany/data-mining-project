# AIE323 · Project 3: Student Academic Performance & Risk Analysis

Predicts a student's final grade (`G3`, 0-20) and risk level from the UCI Student Performance
data (Portuguese course, 649 students, 33 columns), in two stages so no grade leaks into the
early-warning model:

- **Track A, early warning:** no `G1`/`G2`.
- **Track B, mid-term:** uses `G1`, `G2` and features derived from them.

**Live app:** `<ADD PUBLIC STREAMLIT URL HERE>`  ·  **Demo video:** `<ADD LINK>`  ·  **Report:** `<ADD LINK>`

| Member | Folder | Part |
| --- | --- | --- |
| 1 | `Member1_EDA/` | Data understanding and EDA (12 plots with written interpretations) |
| 2 | `Member2_Preprocessing/` | Stratified 519/130 split, outliers, encoding, scaling, feature engineering and selection |
| 3 | `Member3_Classification/` | 3-class risk and binary fail models, imbalance, tuning, error analysis |
| 4 | `Member4_Regression/` | Final-grade regression |
| 5 | `Member5_Clustering_FeatureSelection/` | K-Means / DBSCAN student groups and feature selection |
| 6 | `Member6_Deployment/` | Streamlit app that loads the saved models |

## Main results (held-out 130 students, seed 42)

| Task | Track A (early) | Track B (mid-term) |
| --- | --- | --- |
| 3-class risk (macro-F1 / High Risk recall / ROC-AUC) | 0.43 / 0.25 / 0.68 (Hist Gradient Boosting) | 0.78 / 0.75 / 0.95 (Logistic Regression) |
| Fail flag (recall / false-alarm rate / PR-AUC) | 0.50 / 0.19 / 0.37 | 0.90 / 0.10 / 0.88 (Random Forest) |
| Grade regression (MAE / RMSE / R²) | 2.06 / 3.08 / 0.20 | 0.76 / 1.23 / 0.87 |
| Mean-grade baseline (MAE / RMSE) | 2.43 / 3.44 | 2.43 / 3.44 |

Track A is weak (its accuracy is below the majority-class baseline) and is presented in the app
as rough screening only. In Track B, using `G2` directly (MAE 0.62) is slightly better than the
Ridge model on this holdout. See [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

## Setup (Python 3.11+)

    pip install -r requirements.txt

`scikit-learn` must stay at **1.9.1** to load the saved `.joblib` models.
`imbalanced-learn` is needed to reproduce the SMOTE comparison in Member 3.

## Run the app

    streamlit run Member6_Deployment/app.py

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. On https://share.streamlit.io choose **New app**, pick the repo, set the main file to
   `Member6_Deployment/app.py`, and choose Python 3.12.
3. Paste the public URL at the top of this README.

## Reproduce the experiments

Each `MemberN_*` folder has its own copy of `student-por.csv` and runs stand-alone.
Run the notebooks in order 1 → 2 → 3 (Member 3 reads Member 2's `processed/` files, copied into its folder).
Member 4 and 5 also have scripts (`aie323_regression.py`, `aie323_clustering_feature_selection.py`).
Re-running reproduces the published numbers exactly (seed 42).

## Important notice

Risk estimates are associations from one observational dataset, not definitive judgments about any student.
