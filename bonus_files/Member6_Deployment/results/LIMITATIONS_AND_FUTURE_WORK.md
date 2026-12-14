# Limitations and Future Work

All numbers come from the held-out 130 students (20 High Risk, 5 with `G3 = 0`) unless stated.

## Limitations

1. **Small test set.** 130 students and 20 High Risk. A bootstrap gives a Track B macro-F1 of 0.78 (95% interval 0.70-0.85) and a Track B High Risk recall of 0.75 (0.56-0.93), so differences between close models are not reliable.
2. **Early warning (Track A) is weak.** Accuracy 0.477 is below the majority-class baseline 0.546; High Risk recall is 0.25. Demographic and behaviour columns carry little signal (permutation importances at most 0.011). The app warns about this.
3. **Optimistic cross-validation.** Feature selection (Member 2) and tuning used the whole training set, and the scaler was fitted before the folds, which explains part of the gap between CV (Track A 0.59) and test (0.43). No fully nested evaluation was done.
4. **`absences` is used inconsistently.** It is a yearly total without dates, so it may contain information from after the prediction point. Members 4 and 5 exclude it; Member 3's Track A models keep it. A sensitivity check (`Member3_Classification/absences_sensitivity.py`) shows it adds nothing: CV macro-F1 0.582 with and 0.581 without (test 0.430 vs 0.479, within noise). The published models were left unchanged to keep the reported results.
5. **Track B regression does not beat a shortcut.** Using `G2` directly gives MAE 0.615 vs 0.763 for Ridge on the holdout. Ridge won in training CV (RMSE 1.285 vs 1.335) but inside fold noise. Most of Track B's accuracy comes from `G1`/`G2`, not from the other factors.
6. **Hard thresholds and one data source.** Risk classes (G3 below 10, 10-13, 14 and above) are our definition; students near a cut-off are inevitably misclassified (all 26 Track B errors are one level off). Only the Portuguese file (two schools) is used, so transfer to other subjects, schools or years is untested.
7. **Deployed app.** The three models (risk, fail, grade) are separate and can disagree near a boundary; there is no probability calibration, no input logging or drift monitoring, and clusters are descriptive rather than predictive.

## Prioritized improvements

Ordered by expected impact and feasibility.

| # | Improvement | Why it is needed | How to implement | Metric / experiment that proves it |
| :-- | :--- | :--- | :--- | :--- |
| 1 | Nested, repeated cross-validation with selection inside the pipeline | Remove the optimism in CV (limitation 3) | `Pipeline(prep, selector, model)` inside an outer 5x5 repeated stratified CV, tuning in the inner loop | Gap between CV and test macro-F1 (target below 0.05 for Track A) |
| 2 | Predict `G3` with regression, then apply the thresholds (or ordinal classification) | All Track B classification errors are one-level boundary errors; Ridge vs `G2` is unresolved | Ridge / Gradient Boosting on Track B, cut at 9.5 and 13.5, compare with direct classification and with the `G2` shortcut | Macro-F1, adjacent-error rate, quadratic weighted kappa and paired RMSE difference on repeated CV |
| 3 | Add `student-mat.csv` with a `subject` flag | Track A is data-limited (519 training rows) | Concatenate, keep the same preprocessing, split by student so nobody appears in both sets | Track A CV and test macro-F1 and High Risk recall with and without the extra rows |
| 4 | Probability calibration and a cost-based threshold | The app shows probabilities and flags students | `CalibratedClassifierCV` (isotonic/sigmoid) on the fail models; choose the threshold from an assumed cost of a miss vs a false alarm | Brier score, reliability curve, recall at a fixed false-alarm rate |
| 5 | Drop `absences` from Track A and retrain | Makes all members consistent (limitation 4) | Remove `absences_*` from the Track A feature list, refit, regenerate `models/`, rerun the notebook | Same CV macro-F1 within 0.01 and no leakage question left |
| 6 | Monitoring in the app | Class balance and grades change between cohorts | Log inputs and predictions, compare feature distributions with training (PSI) every term | Alert when PSI exceeds 0.2; macro-F1 once final grades arrive |
| 7 | Mixed-type clustering (Gower / GMM) | One-hot + K-Means fits binary and ordinal columns poorly (silhouette 0.07-0.23) | GMM or K-Prototypes on the raw mixed columns | Silhouette on Gower distance, bootstrap ARI above 0.8, holdout eta² |
