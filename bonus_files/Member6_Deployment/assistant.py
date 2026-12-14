"""Smart Data Mining Assistant (bonus task 1).

Every answer is built from tools that read the project's real data (student-por.csv), the saved
model results (results/ and models/) or run the saved models. Nothing is invented:

* With an Anthropic API key the assistant is a Claude model that may ONLY answer through these tools.
* Without a key a rule-based router picks the same tools, so the app still works offline.

Both modes return the tool calls they used, so the answer can be checked against the evidence.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from inference import predict, student_group
from whatif import (LABELS, MIDTERM_ONLY, describe_changes, population_effect, run_scenario, student_row,
                    typical_student, unused_outputs)

HERE = Path(__file__).parent
RES = HERE / "results"
MODELS = HERE / "models"
RISK_BINS = [-1, 9, 13, 20]
RISK_NAMES = ["High Risk", "Medium Risk", "Low Risk"]
TRACK_NAME = {"A": "early warning (no term grades)", "B": "mid-term (uses G1 and G2)"}

# words a user may type -> column(s)
ALIASES = {
    "studytime": ["study time", "studytime", "studying", "study"],
    "failures": ["past failures", "failures", "failure", "failed classes"],
    "absences": ["absences", "absence", "absent"],
    "higher": ["higher education", "university", "higher"],
    "Dalc": ["workday alcohol", "weekday alcohol", "dalc"],
    "Walc": ["weekend alcohol", "walc"],
    "goout": ["going out", "go out", "goout"],
    "freetime": ["free time", "freetime"],
    "internet": ["internet"],
    "health": ["health"],
    "age": ["age"],
    "famrel": ["family relations", "famrel"],
    "Medu": ["mother's education", "mother education", "mother's edu", "medu"],
    "Fedu": ["father's education", "father education", "father's edu", "fedu"],
    "traveltime": ["travel time", "traveltime", "commute"],
    "schoolsup": ["school support", "schoolsup"],
    "famsup": ["family support", "famsup"],
    "paid": ["paid classes", "paid class", "tutoring"],
    "romantic": ["relationship", "romantic"],
    "activities": ["activities"],
    "G1": ["first period grade", "g1"],
    "G2": ["second period grade", "mid-term grade", "midterm grade", "g2"],
    "sex": ["gender", "sex"],
    "school": ["school"],
}
GROUPS = {"alcohol": ["Dalc", "Walc"], "drinking": ["Dalc", "Walc"]}


def _py(o):
    """Make results JSON friendly."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class Knowledge:
    """The tools. Each returns plain facts plus where they came from."""

    def __init__(self, df, models):
        self.df, self.models = df, models
        self.features = [c for c in df.columns if c != "G3"]
        self.view = df.assign(Group=student_group(models, df),
                              Risk=pd.cut(df["G3"], RISK_BINS, labels=RISK_NAMES).astype(str))

    # ---- helpers
    def resolve_feature(self, name):
        n = str(name).strip().lower()
        for c in self.features:
            if n == c.lower() or n == LABELS[c].lower():
                return c
        for c, words in ALIASES.items():
            if n in words:
                return c
        raise ValueError(f"Unknown feature '{name}'. Known features: {', '.join(self.features)}")

    # ---- tools
    def dataset_overview(self):
        d = self.df
        risk = self.view["Risk"].value_counts().reindex(RISK_NAMES, fill_value=0)
        return {"source": "data/student-por.csv (UCI Student Performance, Portuguese course)",
                "students": len(d), "columns": len(d.columns), "features": self.features,
                "G3_mean": d["G3"].mean(), "G3_median": d["G3"].median(), "G3_min": d["G3"].min(),
                "G3_max": d["G3"].max(), "students_with_G3_zero": int((d["G3"] == 0).sum()),
                "risk_definition": "High Risk: G3 below 10; Medium Risk: 10-13; Low Risk: 14 and above",
                "risk_counts": risk.to_dict(),
                "risk_percent": (risk / len(d) * 100).round(1).to_dict()}

    def grade_by_feature(self, feature):
        c = self.resolve_feature(feature)
        d = self.df
        out = {"source": "data/student-por.csv, computed now", "feature": c, "label": LABELS[c]}
        col = d[c]
        if pd.api.types.is_numeric_dtype(col):
            out["correlation_with_G3"] = col.corr(d["G3"])
            groups = col if col.nunique() <= 6 else pd.cut(col, [col.min() - 1, 0, 2, 5, 10, col.max()]
                                                           if c == "absences" else 4)
        else:
            groups = col
            out["correlation_with_G3"] = None
        t = d.groupby(groups, observed=True)["G3"].agg(["count", "mean"]).round(2)
        out["mean_G3_by_value"] = {str(k): {"students": int(r["count"]), "mean_G3": float(r["mean"])}
                                   for k, r in t.iterrows()}
        out["note"] = "Association in observational data, not cause and effect."
        return out

    def top_factors(self, track="B"):
        pi = pd.read_csv(RES / "permutation_importance.csv")
        pi = pi[pi["Track"] == track].sort_values("RMSE increase", ascending=False).head(6)
        sel = json.load(open(RES / "selected_features.json"))[track]
        corr = self.df.drop(columns="G3").select_dtypes("number").corrwith(self.df["G3"]).abs()
        corr = corr[[c for c in corr.index if track == "B" or c not in ("G1", "G2")]].sort_values(
            ascending=False).head(5)
        return {"source": "results/permutation_importance.csv (grade regression), "
                          "results/selected_features.json (F-test selection), data correlations",
                "track": track, "stage": TRACK_NAME[track],
                "permutation_importance_rmse_increase": {r["Feature"]: float(r["RMSE increase"])
                                                         for _, r in pi.iterrows()},
                "features_selected_by_feature_selection": sel,
                "strongest_correlations_with_G3": {k: float(v) for k, v in corr.items()},
                "note": "Importance describes what the model uses, not what causes grades."}

    def model_performance(self, track="B"):
        cls = json.load(open(RES / "classification_summary.json"))
        binary = pd.read_csv(MODELS / "final_test_results_binary.csv")
        deployed = binary[(binary["track"] == track) & binary["setting"].str.contains("F2")]  # threshold the app uses
        binary = deployed.iloc[0]
        reg = pd.read_csv(MODELS / "holdout_metrics.csv")
        reg = reg[reg["Track"] == track]
        sel = reg[reg["Role"] == "Selected regressor"].iloc[0]
        base = reg[reg["Role"] == "Baseline"].iloc[0]
        t3 = cls["test_3class"][track]
        three = pd.read_csv(MODELS / "final_test_results_3class.csv")
        majority = float(three[(three["track"] == track) & (three["model"] == "Majority baseline")]["accuracy"].iloc[0])
        return {"source": "models/final_test_results_*.csv, models/holdout_metrics.csv, "
                          "results/classification_summary.json (held-out 130 students)",
                "track": track, "stage": TRACK_NAME[track],
                "risk_model": {"model": t3["model"], "accuracy": t3["accuracy"], "macro_f1": t3["macro_f1"],
                               "recall_high_risk": t3["recall_high"], "roc_auc": t3["roc_auc_ovr"]},
                "fail_model": {"model": binary["model"], "setting": binary["setting"],
                               "recall": binary["recall"], "false_alarm_rate": binary["false_alarm_rate"],
                               "pr_auc": binary["PR_AUC"]},
                "grade_model": {"model": sel["Model"], "MAE": sel["MAE"], "RMSE": sel["RMSE"], "R2": sel["R²"],
                                "baseline_MAE": base["MAE"], "baseline_RMSE": base["RMSE"]},
                "majority_class_baseline_accuracy": majority}

    def cluster_profiles(self):
        t = self.view.groupby("Group").agg(students=("G3", "size"), mean_G3=("G3", "mean"),
                                           mean_studytime=("studytime", "mean"),
                                           mean_failures=("failures", "mean"), mean_goout=("goout", "mean"),
                                           mean_weekend_alcohol=("Walc", "mean"),
                                           mean_mother_edu=("Medu", "mean")).round(2)
        risk = pd.crosstab(self.view["Group"], self.view["Risk"], normalize="index").mul(100).round(1)
        q = pd.read_csv(RES / "final_cluster_quality.csv").iloc[0]
        return {"source": "K-Means groups from the saved clustering model applied to data/student-por.csv; "
                          "results/final_cluster_quality.csv",
                "groups": {g: {**r.to_dict(), "percent_by_risk": risk.loc[g].to_dict()} for g, r in t.iterrows()},
                "silhouette": float(q["silhouette"]),
                "note": "Groups are built without grades; the low silhouette means they are loose, descriptive groups."}

    def predict_student(self, track="B", changes=None, student_index=None):
        base = student_row(self.df, int(student_index)) if student_index is not None else typical_student(self.df)
        o, m, _ = run_scenario(self.models, self.df, base, changes or {}, track)
        actual = int(self.df["G3"].iloc[int(student_index)]) if student_index is not None else None
        return {"source": "saved models in models/ (inference.predict)", "track": track,
                "student": f"row {student_index} of the dataset" if student_index is not None
                else "a typical student (median / most common answers)",
                "actual_G3": actual, "prediction": {k: v for k, v in o.items() if k != "probs"},
                "risk_probabilities": o["probs"]}

    def what_if(self, changes, track="B", student_index=None):
        base = student_row(self.df, int(student_index)) if student_index is not None else typical_student(self.df)
        o, m, _ = run_scenario(self.models, self.df, base, changes, track)
        counts, stats = population_effect(self.models, self.df, changes, track)
        return {"source": "saved models in models/ run on the original and the modified inputs",
                "track": track, "changes": describe_changes(changes),
                "student": f"row {student_index}" if student_index is not None else "a typical student",
                "original": {k: v for k, v in o.items() if k != "probs"},
                "modified": {k: v for k, v in m.items() if k != "probs"},
                "models_that_did_not_react": unused_outputs(o, m),
                "all_students": {"risk_counts_original": counts["Original"].to_dict(),
                                 "risk_counts_modified": counts["Modified"].to_dict(), **stats},
                "note": "Model predictions show associations learned from data, they do not prove that "
                        "changing the input would change a real student's outcome."}

    def limitations(self):
        text = (RES / "LIMITATIONS_AND_FUTURE_WORK.md").read_text(encoding="utf-8")
        body = text.split("## Prioritized improvements")[0]
        items = re.findall(r"^\d+\.\s+\*\*(.+?)\*\*", body, flags=re.M)
        return {"source": "results/LIMITATIONS_AND_FUTURE_WORK.md", "limitations": items,
                "key_points": ["Track A accuracy 0.477 is below the majority-class baseline 0.546",
                               "Test set has only 130 students (20 High Risk)",
                               "Track B accuracy comes mostly from G1/G2"]}

    def run(self, name, args):
        fn = getattr(self, name, None)
        if name.startswith("_") or name in ("run", "resolve_feature") or fn is None:
            raise ValueError(f"unknown tool {name}")
        return _py(fn(**args))


# ----------------------------------------------------------------------------- offline mode

def _alias_pattern():
    pairs = [(w, c) for c, ws in ALIASES.items() for w in ws] + [(w, c) for c, cs in GROUPS.items() for w in [c]]
    pairs.sort(key=lambda p: -len(p[0]))
    return pairs


PAIRS = _alias_pattern()
UP = r"(?:increase|raise|more|extra|additional|add)"
DOWN = r"(?:decrease|reduce|lower|less|fewer|cut|drop)"


def find_features(q):
    """Feature columns mentioned in the question, in order of appearance."""
    q = q.lower()
    found, taken = [], []
    for word, key in PAIRS:
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", q):
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), m.end(), key))
    return sorted(found)


def parse_changes(q, df):
    """Turn 'what if study time 4 and no past failures' into {studytime: 4, failures: 0}."""
    ql = q.lower()
    changes = {}
    for start, end, key in find_features(ql):
        cols = GROUPS.get(key, [key])
        after = ql[end:end + 22]
        before = ql[max(0, start - 18):start]
        value = None
        m = re.match(r"[^0-9a-z]*(?:(?:to|of|is|are|be|at|=|:|equals?|becomes?|was)\s*)*(-?\d+|yes|no)\b", after)
        if m:
            value = m.group(1)
            value = int(value) if re.fullmatch(r"-?\d+", value) else value
        elif re.search(r"\b(no|zero|without|never)\s*$", before):
            value = "no" if key in ("internet", "higher", "paid", "schoolsup", "famsup", "romantic",
                                    "activities") else (1 if key in ("Dalc", "Walc") else 0)
            if key in GROUPS:
                value = 1
        elif re.search(UP + r"\w*\s*(?:in|the|their|his|her|of)?\s*$", before) or re.search(r"\bmore\b", before):
            value = "+1"
        elif re.search(DOWN + r"\w*\s*(?:in|the|their|his|her|of)?\s*$", before):
            value = "-1"
        elif re.search(r"\bwith\s*$", before) and key == "internet":
            value = "yes"
        if value is None:
            continue
        for c in cols:
            if c in df.columns:
                changes[c] = value
    return changes


class OfflineAssistant:
    """Rule-based router: choose the right tool for the question and describe its result."""

    def __init__(self, kb):
        self.kb = kb

    def detect_track(self, q, default):
        ql = q.lower()
        if re.search(r"early|track a|without (term )?grades|no (term )?grades|no g1", ql):
            return "A"
        if re.search(r"mid-?term|track b|with grades", ql):
            return "B"
        return default

    def student_index(self, q):
        m = re.search(r"(?:student|row|record|id)\s*(?:number|no\.?|#)?\s*#?\s*(\d+)", q.lower())
        if m and 0 <= int(m.group(1)) < len(self.kb.df):
            return int(m.group(1))
        return None

    def answer(self, q, track="B"):
        ql, calls = q.lower(), []
        track = self.detect_track(q, track)
        idx = self.student_index(q)

        def call(name, **args):
            res = self.kb.run(name, args)
            calls.append({"tool": name, "arguments": args, "result": res})
            return res

        changes = parse_changes(q, self.kb.df)
        if track == "A":
            changes = {k: v for k, v in changes.items() if k not in MIDTERM_ONLY}
        wants_whatif = re.search(r"what if|what would|what happens|if (the|a|this)? ?student|simulat|"
                                 r"scenario|would .* (change|improve|drop|rise)|increase|reduce|decrease|"
                                 r"raise|lower|cut", ql)
        if changes and wants_whatif:
            r = call("what_if", changes=changes, track=track, **({"student_index": idx} if idx is not None else {}))
            return self._fmt_whatif(r), calls
        if idx is not None and re.search(r"predict|risk|grade|fail|student", ql):
            r = call("predict_student", track=track, student_index=idx)
            return self._fmt_student(r), calls
        if re.search(r"limit|weak|reliab|trust|caveat|problem|bias|should i|can i rely", ql):
            return self._fmt_limits(call("limitations")), calls
        if re.search(r"accura|f1|recall|auc|mae|rmse|r2|r²|perform|how good|how well|best model|baseline|"
                     r"metric|evaluat", ql):
            return self._fmt_perf(call("model_performance", track=track)), calls
        if re.search(r"cluster|group|segment|k-?means", ql):
            return self._fmt_groups(call("cluster_profiles")), calls
        feats = [k for _, _, k in find_features(ql) if k not in GROUPS]
        if feats and re.search(r"grade|g3|score|relat|effect|affect|differ|compare|correl|average|mean|"
                               r"influence|impact|associat", ql):
            return self._fmt_feature(call("grade_by_feature", feature=feats[0])), calls
        if re.search(r"important|factor|driver|feature|predict(or|s)|influence|affect|matter|determin|"
                     r"cause|why", ql):
            return self._fmt_factors(call("top_factors", track=track)), calls
        if re.search(r"how many|dataset|data set|overview|students|columns|average|distribution|"
                     r"describe|summary|risk level|high risk", ql):
            return self._fmt_overview(call("dataset_overview")), calls
        return ("I can only answer from this project's data and results. Try asking about: "
                "**the dataset** (how many students are high risk?), **model quality** (how accurate is "
                "the early warning model?), **important factors**, **how a feature relates to grades** "
                "(average grade by study time), **student groups**, **a specific student** (predict "
                "student 12), or **what-if scenarios** (what if study time is 4 and failures are 0?)."), calls

    # ---- formatters: only restate numbers found in the tool result
    @staticmethod
    def _fmt_overview(r):
        rc, rp = r["risk_counts"], r["risk_percent"]
        return (f"The dataset has **{r['students']} students** and {r['columns']} columns "
                f"({r['features'].__len__()} input features plus the final grade G3). "
                f"G3 averages **{r['G3_mean']:.2f}** (median {r['G3_median']:.0f}, range {r['G3_min']}-{r['G3_max']}), "
                f"and {r['students_with_G3_zero']} students have G3 = 0.\n\n"
                f"Risk levels ({r['risk_definition']}): **High {rc['High Risk']}** ({rp['High Risk']}%), "
                f"**Medium {rc['Medium Risk']}** ({rp['Medium Risk']}%), **Low {rc['Low Risk']}** ({rp['Low Risk']}%).")

    @staticmethod
    def _fmt_feature(r):
        lines = [f"Average final grade (G3) by **{r['label']}**:"]
        for k, v in r["mean_G3_by_value"].items():
            lines.append(f"- {k}: **{v['mean_G3']:.2f}** ({v['students']} students)")
        if r["correlation_with_G3"] is not None:
            lines.append(f"\nCorrelation with G3: **{r['correlation_with_G3']:.2f}**. {r['note']}")
        else:
            lines.append(f"\n{r['note']}")
        return "\n".join(lines)

    @staticmethod
    def _fmt_factors(r):
        pi = ", ".join(f"{LABELS.get(k, k)} ({v:.3f})" for k, v in r["permutation_importance_rmse_increase"].items())
        co = ", ".join(f"{LABELS.get(k, k)} ({v:.2f})" for k, v in r["strongest_correlations_with_G3"].items())
        extra = ("\n\nIn the mid-term stage nearly all accuracy comes from the earlier grades (G1/G2)."
                 if r["track"] == "B" else
                 "\n\nIn the early-warning stage no single factor is strong; past failures matter most.")
        return (f"For the **{r['stage']}** stage:\n- Most important inputs for the grade model "
                f"(increase in RMSE when shuffled): {pi}\n- Strongest absolute correlations with G3: {co}\n"
                f"- Inputs kept by feature selection: {', '.join(r['features_selected_by_feature_selection'])}"
                f"{extra}\n\n_{r['note']}_")

    @staticmethod
    def _fmt_perf(r):
        a, f, g = r["risk_model"], r["fail_model"], r["grade_model"]
        return (f"Held-out test results (130 students) for the **{r['stage']}** stage:\n"
                f"- **Risk (3 classes), {a['model']}:** accuracy {a['accuracy']:.3f}, macro-F1 {a['macro_f1']:.2f}, "
                f"High Risk recall {a['recall_high_risk']:.2f}, ROC-AUC {a['roc_auc']:.2f}\n"
                f"- **Fail flag, {f['model']} ({f['setting']}):** recall {f['recall']:.2f}, "
                f"false-alarm rate {f['false_alarm_rate']:.2f}, PR-AUC {f['pr_auc']:.2f}\n"
                f"- **Final grade, {g['model']}:** MAE {g['MAE']:.2f}, RMSE {g['RMSE']:.2f}, R² {g['R2']:.2f} "
                f"(mean-grade baseline MAE {g['baseline_MAE']:.2f}, RMSE {g['baseline_RMSE']:.2f})"
                + (f"\n\nThe majority-class baseline accuracy is {r['majority_class_baseline_accuracy']:.3f}, "
                   "so early-warning accuracy is below it: use it as rough screening only."
                   if r["track"] == "A" else ""))

    @staticmethod
    def _fmt_groups(r):
        lines = ["Student groups from K-Means on background and behavior (no grades used):"]
        for g, v in r["groups"].items():
            pr = v["percent_by_risk"]
            lines.append(f"- **{g}** ({int(v['students'])} students): mean G3 {v['mean_G3']:.2f}, study time "
                         f"{v['mean_studytime']:.2f}, failures {v['mean_failures']:.2f}, going out "
                         f"{v['mean_goout']:.2f}, weekend alcohol {v['mean_weekend_alcohol']:.2f}; "
                         f"High Risk {pr.get('High Risk', 0):.1f}%, Low Risk {pr.get('Low Risk', 0):.1f}%")
        lines.append(f"\nSilhouette is {r['silhouette']:.2f}. {r['note']}")
        return "\n".join(lines)

    @staticmethod
    def _fmt_student(r):
        p = r["prediction"]
        actual = f" (the recorded final grade is {r['actual_G3']})" if r["actual_G3"] is not None else ""
        return (f"For {r['student']} ({TRACK_NAME[r['track']]}): risk **{p['risk']}**, expected grade "
                f"**{p['expected_grade']}**/20{actual}, fail probability **{p['fail_probability']:.0%}** "
                f"({'flagged' if p['fail_flag'] else 'not flagged'}), student group {p['group']}.\n\n"
                "These are model estimates, not definitive judgments.")

    @staticmethod
    def _fmt_whatif(r):
        o, m, a = r["original"], r["modified"], r["all_students"]
        return (f"What-if for {r['student']} ({TRACK_NAME[r['track']]}), change: **{r['changes']}**.\n"
                f"- Risk: {o['risk']} → **{m['risk']}**\n"
                f"- Expected grade: {o['expected_grade']} → **{m['expected_grade']}**\n"
                f"- Fail probability: {o['fail_probability']:.0%} → **{m['fail_probability']:.0%}**\n\n"
                f"Applied to all {a['students']} students: High Risk {a['risk_counts_original']['High Risk']} → "
                f"**{a['risk_counts_modified']['High Risk']}**, mean expected grade "
                f"{a['mean_grade'][0]:.2f} → **{a['mean_grade'][1]:.2f}**, flagged to fail "
                f"{a['flagged'][0]} → **{a['flagged'][1]}**, {a['changed_risk']} students changed risk level.\n\n"
                + (f"The {', '.join(r['models_that_did_not_react'])} output did not change for this student: that "
                   f"model either does not use this input or is not sensitive to this step.\n\n"
                   if r["models_that_did_not_react"] else "")
                + f"_{r['note']}_")

    @staticmethod
    def _fmt_limits(r):
        return ("Main limitations recorded by the team:\n" + "\n".join(f"- {x}" for x in r["limitations"])
                + "\n\nKey numbers: " + "; ".join(r["key_points"]) + ".")


# ----------------------------------------------------------------------------- LLM mode

TOOL_SPECS = [
    {"name": "dataset_overview", "description": "Dataset size, columns, G3 statistics, risk-level counts.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "grade_by_feature", "description": "Average final grade G3 by the values of one input feature, "
     "plus its correlation with G3.",
     "input_schema": {"type": "object", "properties": {"feature": {"type": "string"}}, "required": ["feature"]}},
    {"name": "top_factors", "description": "Most important features for a stage (A early warning, B mid-term).",
     "input_schema": {"type": "object", "properties": {"track": {"type": "string", "enum": ["A", "B"]}}}},
    {"name": "model_performance", "description": "Held-out test metrics of the risk, fail and grade models "
     "for a stage (A early warning, B mid-term).",
     "input_schema": {"type": "object", "properties": {"track": {"type": "string", "enum": ["A", "B"]}}}},
    {"name": "cluster_profiles", "description": "Profile of the three K-Means student groups.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "predict_student", "description": "Run the saved models for a dataset row (student_index) or a "
     "typical student.",
     "input_schema": {"type": "object", "properties": {
         "track": {"type": "string", "enum": ["A", "B"]}, "student_index": {"type": "integer"},
         "changes": {"type": "object"}}}},
    {"name": "what_if", "description": "Run the saved models on original vs modified inputs. 'changes' maps a "
     "column (e.g. studytime, failures, Dalc, Walc, higher, internet, G2) to a value or a relative step like '+1'.",
     "input_schema": {"type": "object", "properties": {
         "track": {"type": "string", "enum": ["A", "B"]}, "student_index": {"type": "integer"},
         "changes": {"type": "object"}}, "required": ["changes"]}},
    {"name": "limitations", "description": "Known limitations of the project and its models.",
     "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM = ("You are the Smart Data Mining Assistant of a student performance and risk project (UCI Portuguese "
          "course data, 649 students). Answer ONLY with facts returned by your tools; call a tool for every "
          "numeric claim. If the tools cannot answer, say so plainly. Never invent numbers, never claim "
          "causation (the models show associations), and mention the weak early-warning accuracy when "
          "relevant. Keep answers short and cite the figures you used. Stage A = early warning without "
          "term grades, stage B = mid-term with G1 and G2; the current stage is given in each question.")


class LLMAssistant:
    def __init__(self, kb, api_key, model):
        import anthropic
        self.kb, self.model = kb, model
        self.client = anthropic.Anthropic(api_key=api_key)

    def answer(self, q, track="B", history=None):
        messages = [{"role": m["role"], "content": m["content"]} for m in (history or [])][-6:]
        messages.append({"role": "user", "content": f"[Current stage: {track}] {q}"})
        calls = []
        for _ in range(5):
            resp = self.client.messages.create(model=self.model, max_tokens=1000, system=SYSTEM,
                                               tools=TOOL_SPECS, messages=messages)
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text"), calls
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    try:
                        res = self.kb.run(b.name, b.input)
                    except Exception as e:  # report the problem to the model instead of crashing
                        res = {"error": str(e)}
                    calls.append({"tool": b.name, "arguments": b.input, "result": res})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(res)})
            messages.append({"role": "user", "content": results})
        return "I could not finish this question with the available tools.", calls
