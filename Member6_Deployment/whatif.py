"""What-if engine (bonus task 2). Every number comes from the team's saved models via inference.predict.

A 'change' is {feature: value}. A value is an absolute value (3, "yes") or a relative step
("+1", "-2") that is applied to every student and clipped to the data range.
"""
import re

import pandas as pd

from inference import predict, student_group

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home area (U urban, R rural)",
    "famsize": "Family size", "Pstatus": "Parents together (T) or apart (A)",
    "Medu": "Mother's education (0-4)", "Fedu": "Father's education (0-4)",
    "Mjob": "Mother's job", "Fjob": "Father's job", "reason": "Reason for school choice",
    "guardian": "Guardian", "traveltime": "Travel time (1-4)", "studytime": "Weekly study time (1-4)",
    "failures": "Past class failures", "schoolsup": "School support", "famsup": "Family support",
    "paid": "Paid classes", "activities": "Activities", "nursery": "Attended nursery",
    "higher": "Wants higher education", "internet": "Internet at home",
    "romantic": "In a relationship", "famrel": "Family relations (1-5)", "freetime": "Free time (1-5)",
    "goout": "Going out (1-5)", "Dalc": "Workday alcohol (1-5)", "Walc": "Weekend alcohol (1-5)",
    "health": "Health (1-5)", "absences": "Absences", "G1": "First period grade (0-20)",
    "G2": "Second period grade (0-20)",
}

# Inputs offered by default in the simulator (G1/G2 are only used by the mid-term track).
EDITABLE = ["failures", "studytime", "absences", "higher", "Dalc", "Walc", "goout", "freetime",
            "internet", "paid", "schoolsup", "famsup", "G1", "G2"]

# Ready-made scenarios (also used by the assistant and by the written scenario report).
SCENARIOS = {
    "More study time (+1 level)": {"studytime": "+1"},
    "No past failures": {"failures": 0},
    "Less alcohol (workday and weekend = 1)": {"Dalc": 1, "Walc": 1},
    "More past failures (+1)": {"failures": "+1"},
    "Does not want higher education": {"higher": "no"},
    "Second-period grade +2 (mid-term only)": {"G2": "+2"},
}
MIDTERM_ONLY = {"G1", "G2"}


def limits(df, c):
    if c in MIDTERM_ONLY:
        return 0, 20
    return int(df[c].min()), int(df[c].max())


def typical_student(df):
    """The median / most common answer of every column (a neutral starting point)."""
    return {c: (int(df[c].median()) if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode()[0])
            for c in df.columns if c != "G3"}


def student_row(df, index):
    return {c: (int(v) if pd.api.types.is_numeric_dtype(df[c]) else v)
            for c, v in df.drop(columns="G3").iloc[index].items()}


def apply_changes(data, changes, df):
    """Return a copy of `data` (DataFrame) with the changes applied."""
    out = data.copy()
    for c, v in changes.items():
        if c not in out:
            continue
        lo, hi = limits(df, c) if pd.api.types.is_numeric_dtype(df[c]) else (None, None)
        if isinstance(v, str) and re.fullmatch(r"[+-]\d+", v):
            out[c] = (out[c] + int(v)).clip(lo, hi)
        else:
            out[c] = v
    return out


def describe_changes(changes):
    parts = []
    for c, v in changes.items():
        parts.append(f"{LABELS.get(c, c)} {v}" if isinstance(v, str) and v[:1] in "+-" and v[1:].isdigit()
                     else f"{LABELS.get(c, c)} = {v}")
    return "; ".join(parts)


def _summary(result, probs, group):
    r = result.iloc[0]
    return {"risk": r["risk"], "fail_probability": float(r["fail_probability"]),
            "fail_flag": bool(r["fail_flag"]), "expected_grade": float(r["expected_grade"]),
            "group": group, "probs": {k: float(v) for k, v in probs.iloc[0].items()}}


def run_scenario(models, df, base, changes, track):
    """Run the real models on the original and the modified student."""
    original = pd.DataFrame([base])
    modified = apply_changes(original, changes, df)
    both = pd.concat([original, modified], ignore_index=True)
    result, probs = predict(models, both, track)
    groups = student_group(models, both)
    return (_summary(result.iloc[[0]], probs.iloc[[0]], groups.iloc[0]),
            _summary(result.iloc[[1]].reset_index(drop=True), probs.iloc[[1]].reset_index(drop=True),
                     groups.iloc[1]),
            modified.iloc[0].to_dict())


def comparison_table(orig, mod):
    rows = [("Risk level", orig["risk"], mod["risk"]),
            ("Expected final grade (0-20)", f"{orig['expected_grade']:.1f}", f"{mod['expected_grade']:.1f}"),
            ("Fail probability (model score)", f"{orig['fail_probability']:.1%}", f"{mod['fail_probability']:.1%}"),
            ("Flagged as likely to fail", "Yes" if orig["fail_flag"] else "No",
             "Yes" if mod["fail_flag"] else "No"),
            ("Student group", orig["group"], mod["group"])]
    return pd.DataFrame(rows, columns=["Output", "Original", "Modified"])


def probability_table(orig, mod):
    return pd.DataFrame([{"Risk": k, "Scenario": name, "Probability": s["probs"][k]}
                         for name, s in (("Original", orig), ("Modified", mod)) for k in s["probs"]])


def unused_outputs(orig, mod):
    """Names the model outputs that did not react at all (so the app can explain a 'no change')."""
    still = []
    if all(abs(orig["probs"][k] - mod["probs"][k]) < 1e-9 for k in orig["probs"]):
        still.append("risk model")
    if abs(orig["fail_probability"] - mod["fail_probability"]) < 1e-9:
        still.append("fail model")
    if abs(orig["expected_grade"] - mod["expected_grade"]) < 1e-9:
        still.append("grade model")
    return still


def per_change_effects(models, df, base, changes, track):
    """Effect of each changed input on its own (a change-by-change breakdown)."""
    rows = []
    for c, v in changes.items():
        o, m, _ = run_scenario(models, df, base, {c: v}, track)
        rows.append({"Input changed": LABELS.get(c, c),
                     "Change in expected grade": m["expected_grade"] - o["expected_grade"],
                     "Change in fail probability": m["fail_probability"] - o["fail_probability"]})
    return pd.DataFrame(rows)


def sweep(models, df, base, feature, track):
    """Model outputs while one numeric input runs over its whole range (others fixed)."""
    lo, hi = limits(df, feature)
    values = list(range(lo, hi + 1))
    rows = pd.concat([pd.DataFrame([base])] * len(values), ignore_index=True)
    rows[feature] = values
    result, probs = predict(models, rows, track)
    return pd.DataFrame({LABELS[feature]: values, "Fail probability": result["fail_probability"].values,
                         "Expected grade": result["expected_grade"].values,
                         "High Risk probability": probs["High Risk"].values})


def population_effect(models, df, changes, track):
    """Apply the change to every student in the dataset and compare predicted outcomes."""
    X = df.drop(columns="G3")
    before, _ = predict(models, X, track)
    after, _ = predict(models, apply_changes(X, changes, df), track)
    order = ["High Risk", "Medium Risk", "Low Risk"]
    counts = pd.DataFrame({"Original": before["risk"].value_counts().reindex(order, fill_value=0),
                           "Modified": after["risk"].value_counts().reindex(order, fill_value=0)})
    stats = {"students": len(X),
             "mean_fail_prob": (float(before["fail_probability"].mean()), float(after["fail_probability"].mean())),
             "mean_grade": (float(before["expected_grade"].mean()), float(after["expected_grade"].mean())),
             "flagged": (int(before["fail_flag"].sum()), int(after["fail_flag"].sum())),
             "changed_risk": int((before["risk"] != after["risk"]).sum())}
    return counts, stats
