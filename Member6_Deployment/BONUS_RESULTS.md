# Bonus results: assistant questions and what-if scenarios

All numbers below were produced by `bonus_demo.py` and checked against an independent computation.

## Task 1: Smart assistant (3+ questions verified)

### Question 1: How many students are high risk?

The dataset has **649 students** and 33 columns (32 input features plus the final grade G3). G3 averages **11.91** (median 12, range 0-19), and 15 students have G3 = 0.

Risk levels (High Risk: G3 below 10; Medium Risk: 10-13; Low Risk: 14 and above): **High 100** (15.4%), **Medium 355** (54.7%), **Low 194** (29.9%).

**Tools used:** dataset_overview  
**Verification:** `(G3 < 10).sum()` on student-por.csv = 100  
**Result:** matches

### Question 2: What is the average grade by study time?

Average final grade (G3) by **Weekly study time (1-4)**:
- 1: **10.84** (212 students)
- 2: **12.09** (305 students)
- 3: **13.23** (97 students)
- 4: **13.06** (35 students)

Correlation with G3: **0.25**. Association in observational data, not cause and effect.

**Tools used:** grade_by_feature  
**Verification:** `df.groupby('studytime')['G3'].mean()` = 1: 10.84, 2: 12.09, 3: 13.23, 4: 13.06  
**Result:** matches

### Question 3: How accurate is the early warning model?

Held-out test results (130 students) for the **early warning (no term grades)** stage:
- **Risk (3 classes), Hist Gradient Boosting:** accuracy 0.477, macro-F1 0.43, High Risk recall 0.25, ROC-AUC 0.68
- **Fail flag, Hist Gradient Boosting (threshold 0.40 (F2-tuned)):** recall 0.50, false-alarm rate 0.19, PR-AUC 0.37
- **Final grade, Gradient Boosting Regressor:** MAE 2.06, RMSE 3.08, R² 0.20 (mean-grade baseline MAE 2.43, RMSE 3.44)

The majority-class baseline accuracy is 0.546, so early-warning accuracy is below it: use it as rough screening only.

**Tools used:** model_performance  
**Verification:** `models/final_test_results_3class.csv`: accuracy 0.477, macro-F1 0.43; `final_test_results_binary.csv`: fail recall 0.50  
**Result:** matches

### Question 4: Predict student 12

For row 12 of the dataset (mid-term (uses G1 and G2)): risk **Low Risk**, expected grade **13.3**/20 (the recorded final grade is 12), fail probability **0%** (not flagged), student group Group 3.

These are model estimates, not definitive judgments.

**Tools used:** predict_student  
**Verification:** `inference.predict` on row 12: Low Risk, expected grade 13.3  
**Result:** matches

### Question 5: What is the weather today?

I can only answer from this project's data and results. Try asking about: **the dataset** (how many students are high risk?), **model quality** (how accurate is the early warning model?), **important factors**, **how a feature relates to grades** (average grade by study time), **student groups**, **a specific student** (predict student 12), or **what-if scenarios** (what if study time is 4 and failures are 0?).

**Tools used:** none  
**Verification:** no tool applies, so no number is given (it does not invent an answer)  
**Result:** matches

## Task 2: What-if analysis (3+ scenarios)

Predictions show associations learned from data; they do not establish causation.

### Scenario 1: student 148, No past failures (early warning)

| Output | Original | Modified |
| --- | --- | --- |
| Risk level | High Risk | Medium Risk |
| Expected grade | 8.5 | 12.2 |
| Fail probability | 86% | 55% |

**Interpretation:** Student 148 has one past failure. The early-warning models lean strongly on `failures`, so removing it lowers the predicted risk. In the data, students with past failures have lower grades; this does not prove that erasing a failure would raise this student's grade.

### Scenario 2: student 16, More past failures (+1) (mid-term)

| Output | Original | Modified |
| --- | --- | --- |
| Risk level | Low Risk | Medium Risk |
| Expected grade | 13.9 | 13.6 |
| Fail probability | 0% | 16% |

**Interpretation:** At mid-term this student is Low Risk because G1/G2 are 13. One extra failure moves the fail probability from 0 to about 16% and the grade slightly down: grades dominate at mid-term, failures only nudge the result.

### Scenario 3: student 3, Does not want higher education (early warning)

| Output | Original | Modified |
| --- | --- | --- |
| Risk level | Low Risk | Medium Risk |
| Expected grade | 14.3 | 12.5 |
| Fail probability | 3% | 17% |

**Interpretation:** Student 3 is Low Risk in early warning. The `higher` answer is one of the inputs the early-warning models react to, so switching it to 'no' moves the student to Medium Risk. It is a marker associated with lower grades, not a lever.

### Scenario 4: student 1, Second-period grade +2 (mid-term only) (mid-term)

| Output | Original | Modified |
| --- | --- | --- |
| Risk level | Medium Risk | Low Risk |
| Expected grade | 11.6 | 13.1 |
| Fail probability | 20% | 18% |

**Interpretation:** A 2-point higher G2 changes the expected grade by about 1.5 and moves the student from Medium to Low Risk: at mid-term G2 is by far the strongest input.
