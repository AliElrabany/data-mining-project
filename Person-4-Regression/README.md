# AIE323 · Student Performance Regression

**Member 4 · Final-grade prediction**

Predict the final Portuguese course grade, `G3`, on a 0–20 scale. The project uses 649 student records from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student).

## Run the project

**Google Colab.** Upload `AIE323-Final-Grade-Regression.ipynb` from the extracted ZIP. To use the bundled dataset, upload `student-por.csv` to the Colab **Files** pane. Then select **Runtime → Run all**.

**Local Python.** Extract the ZIP, open a terminal in the extracted folder, and run:

```bash
python -m pip install -r requirements.txt
python aie323_regression.py
```

The script reads the bundled CSV and writes the trained models, metrics, predictions, and plots to `regression_results/`. It also creates `regression_results.zip`.

## How the models were evaluated

| Track | When the estimate is made | Grade inputs | Selected model |
| --- | --- | --- | --- |
| A | Before term grades are available | No term grades | Gradient Boosting Regressor |
| B | After both terms have been graded | `G1`, `G2`, and features derived from them | Ridge Regression |

The split uses 519 training records and 130 holdout records, with seed 42 and stratification by final-grade risk band. Ridge, Random Forest, and Gradient Boosting were compared using two repeats of five-fold cross-validation on the training data. Models were selected by mean validation RMSE and then evaluated on the holdout.

Both regression tracks exclude `absences` because the dataset reports a total without recording dates. This follows the regression prediction cutoff. The classification and clustering parts used the available total under a different feature setup.

## Holdout results

| Track | Model or benchmark | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| A and B | Training-mean baseline | 2.426 | 3.444 | −0.0005 |
| A | Gradient Boosting Regressor | 2.064 | 3.084 | 0.197 |
| B | Ridge Regression | 0.763 | 1.229 | 0.873 |
| B | Use `G2` directly | 0.615 | 1.164 | 0.886 |

**Track B takeaway.** Ridge had the lowest training cross-validation RMSE for Track B. On the holdout, using `G2` directly had the lowest MAE and RMSE. The second-term grade already matched the final grade for 70 of the 130 holdout students, and Ridge's adjustments increased average absolute error on this split.

## Files

| File | Contents |
| --- | --- |
| `AIE323-Final-Grade-Regression.ipynb` | Colab notebook with saved outputs |
| `aie323_regression.py` | Local training and evaluation script |
| `requirements.txt` | Python packages for local execution |
| `student-por.csv` | Portuguese course data |
| `regression_results/` | Both trained models, cross-validation and holdout results, predictions, and diagnostic plots |
