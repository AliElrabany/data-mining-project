"""Sensitivity check: does the Track A classifier need `absences`?

`absences` is a yearly total with no dates, so for an early-warning model it may contain
information from after the prediction point. Members 4 and 5 therefore exclude it.
Member 3's saved model keeps it, so here we refit the SAME tuned Track A model with and
without the two absences columns and compare. Run from this folder after the notebook:
    python absences_sensitivity.py      -> models/absences_sensitivity.csv
"""
import joblib, pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

bundle = joblib.load("models/risk_3class_trackA.joblib")
features, model = bundle["features"], bundle["model"]
drop = [f for f in features if "absen" in f]
Xtr, Xte = pd.read_csv("processed/X_train_trackA.csv"), pd.read_csv("processed/X_test_trackA.csv")
ytr = pd.read_csv("processed/y_train.csv")["Risk_Category"]
yte = pd.read_csv("processed/y_test.csv")["Risk_Category"]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7)

rows = []
for name, cols in [("with absences (deployed)", features), ("without absences", [f for f in features if f not in drop])]:
    scores = cross_val_score(clone(model), Xtr[cols], ytr, cv=cv, scoring="f1_macro", n_jobs=-1)
    fitted = clone(model).fit(Xtr[cols], ytr)
    pred = fitted.predict(Xte[cols])
    rows.append({"feature_set": name, "n_features": len(cols),
                 "cv_macro_f1": round(scores.mean(), 3), "cv_std": round(scores.std(), 3),
                 "test_macro_f1": round(f1_score(yte, pred, average="macro"), 3),
                 "test_accuracy": round(accuracy_score(yte, pred), 3),
                 "test_recall_high": round(recall_score(yte, pred, labels=["High Risk"], average=None)[0], 3)})
out = pd.DataFrame(rows)
out.to_csv("models/absences_sensitivity.csv", index=False)
print(out.to_string(index=False))
