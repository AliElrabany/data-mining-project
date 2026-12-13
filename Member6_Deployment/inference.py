"""Connects the team's saved models to raw student records (same steps as training)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FENCE = 15.0  # absences cap, computed by Member 2 on the training set

def build_features(data):
    """Same feature engineering as Member 2's notebook."""
    out = data.drop(columns=["G3"], errors="ignore").copy()
    maps = {"school": {"GP": 0, "MS": 1}, "sex": {"F": 0, "M": 1}, "address": {"R": 0, "U": 1},
            "famsize": {"LE3": 0, "GT3": 1}, "Pstatus": {"A": 0, "T": 1}}
    for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]:
        maps[c] = {"no": 0, "yes": 1}
    for c, m in maps.items():
        out[c] = data[c].map(m)
    out["failures_grp"] = data["failures"].clip(upper=2)
    out["has_failed"] = (data["failures"] >= 1).astype(int)
    out["absences_capped"] = data["absences"].clip(upper=FENCE)
    out["absences_log"] = np.log1p(out["absences_capped"])
    out["high_absence"] = (data["absences"] > FENCE).astype(int)
    out["parent_edu_mean"] = (data["Medu"] + data["Fedu"]) / 2
    out["parent_edu_max"] = data[["Medu", "Fedu"]].max(axis=1)
    out["alc_total"] = data["Dalc"] + data["Walc"]
    out["social_index"] = data["goout"] + data["freetime"]
    out["any_support"] = (data[["schoolsup", "famsup", "paid"]] == "yes").any(axis=1).astype(int)
    out["low_study"] = (data["studytime"] == 1).astype(int)
    out["overage"] = (data["age"] >= 18).astype(int)
    if "G1" in data and "G2" in data:
        out["grade_trend"] = data["G2"] - data["G1"]
        out["grade_mean"] = (data["G1"] + data["G2"]) / 2
        out["G2_zero"] = (data["G2"] == 0).astype(int)
    return out

def load_models():
    load = lambda name: joblib.load(Path(__file__).parent / "models" / f"{name}.joblib")
    models = {t: {"prep": load(f"preprocessor_track{t}"), "risk": load(f"risk_3class_track{t}"),
                  "fail": load(f"fail_binary_track{t}"), "reg": load(f"regression_track_{t}")}
              for t in "AB"}
    models["cluster"] = load("clustering_feature_selection")
    return models

def predict(models, data, track):
    """Return risk category, probabilities, fail flag and expected grade for raw rows."""
    m = models[track]
    if track == "A":  # early warning must not see the term grades
        data = data.drop(columns=["G1", "G2", "G3"], errors="ignore")
    feats = build_features(data)
    X = m["prep"].transform(feats[list(m["prep"].feature_names_in_)])
    probs = pd.DataFrame(m["risk"]["model"].predict_proba(X[m["risk"]["features"]]),
                         columns=m["risk"]["model"].classes_, index=data.index)
    # classes may be stored as codes; the saved list gives their names in the same order
    probs.columns = m["risk"]["classes"]
    fail = m["fail"]["model"].predict_proba(X[m["fail"]["features"]])[:, 1]
    # Member 4 keeps his own preprocessing inside the pipeline
    reg_input = feats if track == "B" else data
    raw = data.copy()
    for c in ["grade_mean", "grade_trend", "G2_zero"]:
        if c in reg_input:
            raw[c] = reg_input[c]
    grade = m["reg"]["pipeline"].predict(raw[m["reg"]["features"]]).clip(0, 20)
    return pd.DataFrame({"risk": probs.idxmax(axis=1), "fail_probability": fail,
                         "fail_flag": fail >= m["fail"]["threshold"],
                         "expected_grade": grade.round(1)}, index=data.index), probs

def student_group(models, data):
    c = models["cluster"]
    prep = c["preprocessor_track_A"]
    X = pd.DataFrame(prep.transform(data[list(prep.feature_names_in_)]),
                     columns=prep.get_feature_names_out(), index=data.index)
    remap = c["view1_label_order"]
    ids = c["view1_kmeans"].predict(X.to_numpy())
    return pd.Series([f"Group {remap[i] + 1}" for i in ids], index=data.index)
