# Student Academic Performance & Risk Analysis (AIE323, Project 3)

## Run
From inside `Member6_Deployment/`:

    pip install -r requirements.txt
    streamlit run app.py

Python 3.11 or newer. scikit-learn must stay at 1.9.1 to load the saved models.

## Notes
- The app asks for the same raw columns as the UCI file; CSV uploads are checked (columns, whole numbers in range, allowed labels). Harmless differences such as `Yes ` or `gp` are corrected automatically.
- Early warning (Track A) is weak by design of the data; the app says so. Risk estimates are not definitive judgments.
- Project-wide limits and next steps: `../LIMITATIONS_AND_FUTURE_WORK.md`.

## Deploy
Push the project to a public GitHub repo. On share.streamlit.io create an app with
`Member6_Deployment/app.py` as the main file and pick Python 3.12.

## Files
- `app.py`: interface
- `inference.py`: feature engineering and model integration
- `models/`: saved models from Members 2 to 5
- `data/student-por.csv`: UCI Student Performance

## Bonus features (AIE323 Data Mining Project Bonus)

Both features live in the deployed app as two extra tabs.

### Task 1: Smart assistant (tab "Smart assistant")
- Ask about the dataset, model results, important factors, student groups, a specific student (`predict student 12`) or a what-if.
- The assistant is connected to the real project: `data/student-por.csv`, `models/*.csv`, `results/*` (copies of the team's result files) and the saved models. It answers only through eight tools in `assistant.py` and shows the tool calls and raw results as evidence under each answer. A question the tools cannot answer gets an honest "I can only answer from this project" message.
- Two modes: **built-in** (rule-based routing to the tools, works with no key, used by default) and **language-model mode** (add `ANTHROPIC_API_KEY` to the Streamlit secrets, see `.streamlit/secrets.toml.example`; Claude then phrases the answers but can only use the same tools).

### Task 2: What-if analysis (tab "What-if analysis")
- Start from a typical student or any row of the dataset, move sliders / selections (or pick a ready-made scenario) and the saved risk, fail and grade models re-run.
- Charts: original vs modified risk probabilities, effect of each change on its own, the same change applied to all 649 students, and a sensitivity sweep over one input.
- The app says when an output did not react and repeats that predictions show associations, not causation.

### Testing the bonus
    python bonus_demo.py

runs five assistant questions and four what-if scenarios, checks each against an independent computation and writes `BONUS_RESULTS.md` (the evidence for the report and the demo).
