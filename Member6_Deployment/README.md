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
