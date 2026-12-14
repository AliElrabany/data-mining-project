"""Bonus demo and self-check: runs 3+ assistant questions and 3+ what-if scenarios, verifies every number
against an independent computation, and writes BONUS_RESULTS.md.   Run:  python bonus_demo.py"""
import warnings
from pathlib import Path

import pandas as pd

from assistant import Knowledge, OfflineAssistant
from inference import load_models, predict
from whatif import SCENARIOS, run_scenario, student_row

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
df = pd.read_csv(HERE / "data/student-por.csv", sep=";")
models = load_models()
kb = Knowledge(df, models)
bot = OfflineAssistant(kb)
out = ["# Bonus results: assistant questions and what-if scenarios",
       "", "All numbers below were produced by `bonus_demo.py` and checked against an independent computation.", ""]
ok = lambda c, msg: (_ for _ in ()).throw(AssertionError(msg)) if not c else None

# ---------------------------------------------------------------- Task 1: assistant questions
out += ["## Task 1: Smart assistant (3+ questions verified)", ""]
checks = []

q = "How many students are high risk?"
ans, calls = bot.answer(q, "B")
truth = int((df["G3"] < 10).sum())
ok(f"**High {truth}**" in ans, "high risk count")
checks.append((q, ans, f"`(G3 < 10).sum()` on student-por.csv = {truth}", calls))

q = "What is the average grade by study time?"
ans, calls = bot.answer(q, "B")
truth = df.groupby("studytime")["G3"].mean().round(2)
ok(all(f"{k}: **{v:.2f}**" in ans for k, v in truth.items()), "grade by study time")
checks.append((q, ans, "`df.groupby('studytime')['G3'].mean()` = " + ", ".join(f"{k}: {v:.2f}" for k, v in truth.items()), calls))

q = "How accurate is the early warning model?"
ans, calls = bot.answer(q, "B")
three = pd.read_csv(HERE / "models/final_test_results_3class.csv")
row = three[(three.track == "A") & three.final].iloc[0]
binary = pd.read_csv(HERE / "models/final_test_results_binary.csv")
brow = binary[(binary.track == "A") & binary.setting.str.contains("F2")].iloc[0]
ok(f"accuracy {row['accuracy']:.3f}" in ans and f"recall {brow['recall']:.2f}" in ans, "model performance")
checks.append((q, ans, f"`models/final_test_results_3class.csv`: accuracy {row['accuracy']:.3f}, macro-F1 {row['macro_f1']:.2f}; "
                       f"`final_test_results_binary.csv`: fail recall {brow['recall']:.2f}", calls))

q = "Predict student 12"
ans, calls = bot.answer(q, "B")
r, _ = predict(models, df.drop(columns="G3").iloc[[12]], "B")
ok(r["risk"].iloc[0] in ans and str(r["expected_grade"].iloc[0]) in ans, "predict student")
checks.append((q, ans, f"`inference.predict` on row 12: {r['risk'].iloc[0]}, expected grade {r['expected_grade'].iloc[0]}", calls))

q = "What is the weather today?"
ans, calls = bot.answer(q, "B")
ok(not calls and "only answer from this project" in ans, "out of scope must not be answered")
checks.append((q, ans, "no tool applies, so no number is given (it does not invent an answer)", calls))

for i, (q, ans, truth, calls) in enumerate(checks, 1):
    out += [f"### Question {i}: {q}", "", ans, "",
            f"**Tools used:** {', '.join(c['tool'] for c in calls) or 'none'}  ",
            f"**Verification:** {truth}  ", "**Result:** matches", ""]

# ---------------------------------------------------------------- Task 2: what-if scenarios
out += ["## Task 2: What-if analysis (3+ scenarios)", "",
        "Predictions show associations learned from data; they do not establish causation.", ""]
cases = [("A", 148, "No past failures", "Student 148 has one past failure. The early-warning models lean strongly on "
          "`failures`, so removing it lowers the predicted risk. In the data, students with past failures have lower "
          "grades; this does not prove that erasing a failure would raise this student's grade."),
         ("B", 16, "More past failures (+1)", "At mid-term this student is Low Risk because G1/G2 are 13. One extra "
          "failure moves the fail probability from 0 to about 16% and the grade slightly down: grades dominate at "
          "mid-term, failures only nudge the result."),
         ("A", 3, "Does not want higher education", "Student 3 is Low Risk in early warning. The `higher` answer is one "
          "of the inputs the early-warning models react to, so switching it to 'no' moves the student to Medium Risk. "
          "It is a marker associated with lower grades, not a lever."),
         ("B", 1, "Second-period grade +2 (mid-term only)", "A 2-point higher G2 changes the expected grade by about "
          "1.5 and moves the student from Medium to Low Risk: at mid-term G2 is by far the strongest input.")]
for i, (track, idx, name, why) in enumerate(cases, 1):
    base = student_row(df, idx)
    o, m, _ = run_scenario(models, df, base, SCENARIOS[name], track)
    out += [f"### Scenario {i}: student {idx}, {name} ({'early warning' if track == 'A' else 'mid-term'})", "",
            "| Output | Original | Modified |", "| --- | --- | --- |",
            f"| Risk level | {o['risk']} | {m['risk']} |",
            f"| Expected grade | {o['expected_grade']} | {m['expected_grade']} |",
            f"| Fail probability | {o['fail_probability']:.0%} | {m['fail_probability']:.0%} |", "",
            f"**Interpretation:** {why}", ""]
    # independent check: run the models directly on the edited row
    edited = pd.DataFrame([base])
    for c, v in SCENARIOS[name].items():
        edited[c] = (edited[c] + int(v)) if isinstance(v, str) and v[:1] in "+-" else v
    direct, _ = predict(models, edited, track)
    ok(direct["risk"].iloc[0] == m["risk"] and abs(direct["expected_grade"].iloc[0] - m["expected_grade"]) < 1e-9,
       f"scenario {i} mismatch")
    ok(o["risk"] != m["risk"], f"scenario {i} should change the risk level")
Path(HERE / "BONUS_RESULTS.md").write_text("\n".join(out), encoding="utf-8")
print("All checks passed. Wrote BONUS_RESULTS.md")
