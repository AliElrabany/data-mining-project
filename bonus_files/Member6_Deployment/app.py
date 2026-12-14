from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from assistant import Knowledge, LLMAssistant, OfflineAssistant
from inference import load_models, predict, student_group
import whatif as wi
from whatif import LABELS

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
one, batch, data_tab, groups, quality, sim, chat = st.tabs(
    ["One student", "Upload CSV", "Data overview", "Student groups", "Model quality",
     "What-if analysis", "Smart assistant"])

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


# ------------------------------------------------------------------ bonus 2: what-if analysis
with sim:
    st.subheader("What-if analysis")
    st.caption("Change a student's inputs and watch the saved models re-run. Predictions show associations "
               "learned from the data. They do not prove that changing an input would change a real outcome.")
    c1, c2 = st.columns([1, 2])
    mode = c1.radio("Starting student", ["Typical student", "Student from the dataset"], key="wi_mode")
    if mode == "Student from the dataset":
        idx = c2.number_input("Row number (0-648)", 0, len(df) - 1, 0, key="wi_idx")
        base = wi.student_row(df, int(idx))
        c2.caption(f"Recorded final grade of this student: {int(df['G3'].iloc[int(idx)])}")
    else:
        base = wi.typical_student(df)
    editable = [c for c in wi.EDITABLE if track == "B" or c not in wi.MIDTERM_ONLY]
    scenario = st.selectbox("Ready-made scenario (or choose Custom and set the controls below)",
                            ["Custom"] + [n for n, ch in wi.SCENARIOS.items()
                                          if track == "B" or not set(ch) & wi.MIDTERM_ONLY], key="wi_scn")
    preset = {} if scenario == "Custom" else wi.SCENARIOS[scenario]
    changes = {}
    cols = st.columns(4)
    for i, c in enumerate(editable):
        start = base[c]
        if c in preset:
            v = preset[c]
            start = (min(max(base[c] + int(v), wi.limits(df, c)[0]), wi.limits(df, c)[1])
                     if isinstance(v, str) and v[:1] in "+-" else v)
        key = f"wi_{c}_{scenario}_{mode}_{base[c]}"
        with cols[i % 4]:
            if pd.api.types.is_numeric_dtype(df[c]):
                lo, hi = wi.limits(df, c)
                new = st.slider(LABELS[c], lo, hi, int(start), key=key)
            else:
                options = sorted(df[c].unique())
                new = st.selectbox(LABELS[c], options, options.index(start), key=key)
        if new != base[c]:
            changes[c] = new
    with st.expander("More inputs"):
        others = [c for c in FEATURES if c not in editable and (track == "B" or c not in wi.MIDTERM_ONLY)]
        cols2 = st.columns(4)
        for i, c in enumerate(others):
            with cols2[i % 4]:
                if pd.api.types.is_numeric_dtype(df[c]):
                    lo, hi = wi.limits(df, c)
                    new = st.slider(LABELS[c], lo, hi, int(base[c]), key=f"wi_more_{c}_{mode}_{base[c]}")
                else:
                    options = sorted(df[c].unique())
                    new = st.selectbox(LABELS[c], options, options.index(base[c]), key=f"wi_more_{c}_{mode}_{base[c]}")
            if new != base[c]:
                changes[c] = new
    if not changes:
        st.info("Nothing changed yet. Move a slider or pick a scenario. If a scenario changes nothing, this "
                "student already has those values (for example no past failures): pick a student from the "
                "dataset who has past failures, or another scenario.")
    else:
        orig, mod, _ = wi.run_scenario(models, df, base, changes, track)
        st.markdown(f"**Changes:** {wi.describe_changes(changes)}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Risk level", mod["risk"], f"was {orig['risk']}", delta_color="off")
        m2.metric("Expected final grade", f"{mod['expected_grade']} / 20",
                  f"{mod['expected_grade'] - orig['expected_grade']:+.1f}")
        m3.metric("Chance of failing", f"{mod['fail_probability']:.0%}",
                  f"{(mod['fail_probability'] - orig['fail_probability']) * 100:+.0f} points", delta_color="inverse")
        m4.metric("Student group", mod["group"], f"was {orig['group']}", delta_color="off")
        silent = wi.unused_outputs(orig, mod)
        if silent:
            st.warning("No change in the " + ", ".join(silent) + ": it either does not use these inputs or is "
                       "not sensitive to this step. Only the outputs that moved are meaningful.")
        left, right = st.columns(2)
        left.plotly_chart(px.bar(wi.probability_table(orig, mod), x="Risk", y="Probability", color="Scenario",
                                 barmode="group", range_y=[0, 1], title="Risk probabilities"),
                          )
        eff = wi.per_change_effects(models, df, base, changes, track)
        right.plotly_chart(px.bar(eff.melt("Input changed", var_name="Output", value_name="Change"),
                                  x="Change", y="Input changed", color="Output", orientation="h", barmode="group",
                                  title="Effect of each change on its own"))
        st.dataframe(wi.comparison_table(orig, mod), hide_index=True)
        counts, stats = wi.population_effect(models, df, changes, track)
        st.markdown("**The same change applied to all students in the dataset**")
        p1, p2 = st.columns(2)
        p1.plotly_chart(px.bar(counts.reset_index(names="Risk").melt("Risk", var_name="Scenario", value_name="Students"),
                               x="Risk", y="Students", color="Scenario", barmode="group",
                               category_orders={"Risk": list(COLORS)}))
        with p2:
            st.metric("Students predicted High Risk", counts.loc["High Risk", "Modified"],
                      int(counts.loc["High Risk", "Modified"] - counts.loc["High Risk", "Original"]),
                      delta_color="inverse")
            st.metric("Mean expected grade", f"{stats['mean_grade'][1]:.2f}",
                      f"{stats['mean_grade'][1] - stats['mean_grade'][0]:+.2f}")
            st.metric("Students whose risk level changed", stats["changed_risk"])
        st.caption("Predictions for all 649 students include the 519 used for training, so treat the "
                   "population view as an illustration of model behaviour, not as a forecast.")
    st.markdown("**Sensitivity: sweep one input over its whole range (other inputs stay as above)**")
    sweep_options = [c for c in editable if pd.api.types.is_numeric_dtype(df[c])]
    sweep_c = st.selectbox("Input to sweep", sweep_options, format_func=LABELS.get, key="wi_sweep")
    sw = wi.sweep(models, df, wi.apply_changes(pd.DataFrame([base]), changes, df).iloc[0].to_dict(), sweep_c, track)
    st.plotly_chart(px.line(sw.melt(LABELS[sweep_c], var_name="Output", value_name="Value",
                                    value_vars=["Fail probability", "High Risk probability"]),
                            x=LABELS[sweep_c], y="Value", color="Output", markers=True, range_y=[0, 1]),
                    )
    st.plotly_chart(px.line(sw, x=LABELS[sweep_c], y="Expected grade", markers=True))

# ------------------------------------------------------------------ bonus 1: smart data mining assistant
with chat:
    st.subheader("Smart data mining assistant")
    st.caption("Ask about the dataset, model results, important factors, student groups, a specific student "
               "or a what-if. Answers are built only from this project's data and saved models; the evidence "
               "for each answer is shown below it so you can check it.")
    kb = Knowledge(df, models)
    try:  # no secrets file (local run) simply means built-in mode
        api_key = st.secrets.get("ANTHROPIC_API_KEY") or None
        llm_model = st.secrets.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    except Exception:
        api_key, llm_model = None, None
    if api_key:
        bot = LLMAssistant(kb, api_key, llm_model)
        st.success("Language-model mode: Claude answers through the project's tools.")
    else:
        bot = OfflineAssistant(kb)
        st.info("Built-in mode: questions are matched to the project's tools (no external AI key needed). "
                "Add ANTHROPIC_API_KEY to the app secrets to let a language model phrase the answers.")
    examples = ["How many students are high risk?", "How accurate is the early warning model?",
                "What is the average grade by study time?", "What if study time is 4 and failures are 0?",
                "Which factors matter most at mid-term?", "Describe the student groups", "Predict student 12",
                "What are the limitations of this project?"]
    if "chat" not in st.session_state:
        st.session_state.chat = []
    picked = st.selectbox("Example questions", [""] + examples, key="chat_example")
    typed = st.chat_input("Ask a question about the data, the models or a what-if")
    question = typed or (picked if picked and picked != st.session_state.get("last_example") else None)
    if picked and not typed:
        st.session_state.last_example = picked
    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("calls"):
                with st.expander("Evidence (tools and raw results)"):
                    for call in turn["calls"]:
                        st.code(f"{call['tool']}({call['arguments']})")
                        st.json(call["result"], expanded=False)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            if api_key:
                answer, calls = bot.answer(question, track, st.session_state.chat)
            else:
                answer, calls = bot.answer(question, track)
        except Exception as e:
            answer, calls = f"Sorry, something went wrong while answering: {e}", []
        with st.chat_message("assistant"):
            st.markdown(answer)
            if calls:
                with st.expander("Evidence (tools and raw results)"):
                    for call in calls:
                        st.code(f"{call['tool']}({call['arguments']})")
                        st.json(call["result"], expanded=False)
        st.session_state.chat += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer, "calls": calls}]
    st.caption(f"Current stage used for questions: {'mid-term' if track == 'B' else 'early warning'} "
               "(change it at the top of the page, or say 'early warning' in the question).")
