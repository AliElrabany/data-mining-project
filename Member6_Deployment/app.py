from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from inference import load_models, predict, student_group

HERE = Path(__file__).parent  # works from any working directory

st.set_page_config(page_title="Student Risk Analysis", page_icon="🎓", layout="wide")
COLORS = {"High Risk": "#c0392b", "Medium Risk": "#d68910", "Low Risk": "#1e8449"}
TRACKS = {"Mid-term (uses G1 and G2)": "B", "Early warning (no term grades)": "A"}

@st.cache_resource
def get_models():
    return load_models()

@st.cache_data
def get_data():
    return pd.read_csv(HERE / "data/student-por.csv", sep=";")

models, df = get_models(), get_data()
FEATURES = [c for c in df.columns if c != "G3"]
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

def limits(c):
    if c in ("G1", "G2"): return 0, 20
    return int(df[c].min()), int(df[c].max())  # absences: 0-32 in the real data

def tidy_csv(data, needed):
    """Forgive harmless typing differences ('Yes ', 'gp') before validation."""
    data = data.copy()
    data.columns = [str(c).strip() for c in data.columns]
    for c in needed:
        if c in data.columns and not pd.api.types.is_numeric_dtype(df[c]):
            allowed = {str(v).lower(): v for v in df[c].unique()}
            data[c] = data[c].map(lambda v: allowed.get(str(v).strip().lower(), v))
    return data

def check_csv(data, needed):
    missing = [c for c in needed if c not in data.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]
    if data.empty:
        return ["The file has no rows."]
    problems = []
    for c in needed:
        if pd.api.types.is_numeric_dtype(df[c]):
            lo, hi = limits(c)
            values = pd.to_numeric(data[c], errors="coerce")
            if not (values.between(lo, hi) & (values % 1 == 0)).all():  # also rejects empty cells
                problems.append(f"{c}: must be a whole number from {lo} to {hi}")
        elif not data[c].isin(df[c].unique()).all():
            problems.append(f"{c}: allowed values are {', '.join(df[c].unique())}")
    return problems

def explain(row, track, label):
    """Change in the predicted class probability when each answer is replaced by a typical one."""
    columns = [c for c in FEATURES if track == "B" or c not in ("G1", "G2")]
    rows = pd.concat([row] * (len(columns) + 1), ignore_index=True)
    for i, c in enumerate(columns, start=1):
        numeric = pd.api.types.is_numeric_dtype(df[c])
        rows.loc[i, c] = int(df[c].median()) if numeric else df[c].mode()[0]
    p = predict(models, rows, track)[1][label]
    out = pd.DataFrame({"Factor": [LABELS[c] for c in columns], "Effect": p[0] - p[1:].values})
    return out.loc[out["Effect"].abs().sort_values().tail(6).index]

st.title("Student performance and risk analysis")
st.warning("Risk estimates are not definitive judgments about any student. "
           "Use them only to decide who may need extra support.")
track = TRACKS[st.radio("Prediction stage", list(TRACKS), horizontal=True)]
if track == "A":
    st.info("Early warning is much less accurate than mid-term. On the test set it found only "
            "about 1 in 4 high-risk students, so a low-risk result does not rule out risk. "
            "Absences are a yearly total, so only the risk and fail models use them "
            "(removing them did not change cross-validated accuracy).")
needed = [c for c in FEATURES if track == "B" or c not in ("G1", "G2")]
one, batch, data_tab, groups, quality = st.tabs(
    ["One student", "Upload CSV", "Data overview", "Student groups", "Model quality"])

with one:
    with st.form("student"):
        cols = st.columns(4)
        values = {}
        for i, c in enumerate(FEATURES):
            if c not in needed:
                values[c] = int(df[c].median())
                continue
            with cols[i % 4]:
                if pd.api.types.is_numeric_dtype(df[c]):
                    values[c] = st.number_input(LABELS[c], *limits(c), int(df[c].median()))
                else:
                    options = sorted(df[c].unique())
                    values[c] = st.selectbox(LABELS[c], options, options.index(df[c].mode()[0]))
        sent = st.form_submit_button("Predict", type="primary")
    if sent:
        row = pd.DataFrame([values])
        result, probs = predict(models, row, track)
        r = result.iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Risk level", r["risk"])
        b.metric("Expected final grade", f"{r['expected_grade']} / 20")
        c.metric("Chance of failing (model score)", f"{r['fail_probability']:.0%}",
                 "Flagged" if r["fail_flag"] else "Not flagged", delta_color="off")
        d.metric("Student group", student_group(models, row).iloc[0])
        chart = probs.iloc[0].rename_axis("Risk").reset_index(name="Probability")
        st.plotly_chart(px.bar(chart, x="Risk", y="Probability", color="Risk",
                               color_discrete_map=COLORS, range_y=[0, 1]))
        st.plotly_chart(px.bar(explain(row, track, r["risk"]), x="Effect", y="Factor",
                               orientation="h", title=f"What moved the {r['risk']} probability"))
        st.caption("Positive bars support this result. This describes the model, not cause and effect. "
                   "The risk, grade and fail models are separate, so they can disagree near a boundary.")

with batch:
    st.download_button("Download sample CSV", df[needed].head(10).to_csv(index=False), "sample.csv")
    file = st.file_uploader("Student records", type="csv")
    if file:
        try:
            data = pd.read_csv(file, sep=None, engine="python").reset_index(drop=True)
            data = tidy_csv(data, needed)
            problems = check_csv(data, needed)
        except Exception as e:
            problems = [f"Could not read the file: {e}"]
        if problems:
            for p in problems:
                st.error(p)
        else:
            data[needed] = data[needed].apply(
                lambda s: s.astype(int) if pd.api.types.is_numeric_dtype(df[s.name]) else s)
            result = pd.concat([data, predict(models, data[needed], track)[0]], axis=1)
            st.dataframe(result)
            st.plotly_chart(px.histogram(result, x="risk", color="risk", color_discrete_map=COLORS))
            st.download_button("Download results", result.to_csv(index=False), "predictions.csv")

view = df.assign(Group=student_group(models, df), Risk=pd.cut(
    df["G3"], [-1, 9, 13, 20], labels=list(COLORS)).astype(str))

with data_tab:
    st.plotly_chart(px.histogram(view, x="G3", color="Risk", color_discrete_map=COLORS,
                                 title="Final grades"))
    factor = st.selectbox("Compare final grade by", needed, format_func=LABELS.get,
                          index=needed.index("studytime"))
    st.plotly_chart(px.box(view, x=factor, y="G3"))

with groups:
    st.subheader("Average profile of each group")
    st.dataframe(view.groupby("Group")[["studytime", "failures", "goout", "Dalc", "Walc",
                                        "Medu", "G3"]].mean().round(2))
    st.plotly_chart(px.histogram(view, x="Group", color="Risk", barmode="group",
                                 color_discrete_map=COLORS,
                                 category_orders={"Group": ["Group 1", "Group 2", "Group 3"]}))
    st.caption("Groups come from K-Means on background and behavior, without any grades or absences.")

with quality:
    st.write("Test set results. A is early warning, B is mid-term.")
    for title, name in [("Three risk levels", "final_test_results_3class"),
                        ("Fail or pass", "final_test_results_binary")]:
        st.subheader(title)
        st.dataframe(pd.read_csv(HERE / f"models/{name}.csv"))
    st.subheader("Final grade regression")
    st.dataframe(pd.read_csv(HERE / "models/holdout_metrics.csv"))
