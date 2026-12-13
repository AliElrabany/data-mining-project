# Student Academic Performance & Risk Analysis (AIE323, Project 3)

## Run
    pip install -r requirements.txt
    streamlit run app.py

Python 3.11 or newer. scikit-learn must stay at 1.9.1 to load the saved models.

## Deploy
Push this folder to a public GitHub repo. On share.streamlit.io create an app with `app.py`
as the main file and pick Python 3.12.

## Files
- `app.py`: interface
- `inference.py`: feature engineering and model integration
- `models/`: saved models from Members 2 to 5
- `data/student-por.csv`: UCI Student Performance
