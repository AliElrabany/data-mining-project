"""Train and evaluate the AIE323 final-grade regression models.

Install: python -m pip install -r requirements.txt
Run: python aie323_regression.py

The script downloads the public Portuguese dataset or uses student-por.csv
in the current directory. Outputs include regression_results.zip and its
unpacked files, including both trained pipelines, tables, and plots.
"""

# 1. Load and verify the data


from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
import hashlib
import json
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "G3"
DATA_FILE = "student-por.csv"
UCI_URLS = [
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip",
]


def portuguese_csv(zip_bytes):
    with ZipFile(BytesIO(zip_bytes)) as archive:
        for member in archive.namelist():
            if Path(member).name == DATA_FILE:
                return archive.read(member)
        for member in archive.namelist():
            if Path(member).name == "student.zip":
                return portuguese_csv(archive.read(member))
    raise KeyError(DATA_FILE)


def load_data_bytes():
    if Path(DATA_FILE).is_file():
        return Path(DATA_FILE).read_bytes(), "local " + DATA_FILE
    failures = []
    for url in UCI_URLS:
        try:
            with urlopen(url, timeout=20) as response:
                return portuguese_csv(response.read()), url
        except (URLError, TimeoutError, BadZipFile, KeyError) as error:
            failures.append(f"{url}: {error}")
    raise RuntimeError("Upload student-por.csv to Colab Files and rerun. " + " | ".join(failures))


data_bytes, data_source = load_data_bytes()
raw = pd.read_csv(BytesIO(data_bytes), sep=";")
if raw.shape != (649, 33) or not {"G1", "G2", TARGET, "absences"}.issubset(raw.columns):
    raise ValueError("Expected the original UCI student-por.csv (649 rows, 33 columns).")
if not raw[TARGET].between(0, 20).all():
    raise ValueError("G3 must be present and between 0 and 20.")

y = raw[TARGET]
risk = pd.cut(y, bins=[-1, 9, 13, 20], labels=["High", "Medium", "Low"])
train_ids, test_ids = train_test_split(
    raw.index, test_size=0.20, random_state=SEED, stratify=risk
)
y_train, y_test = y.loc[train_ids], y.loc[test_ids]
assert len(train_ids) == 519 and len(test_ids) == 130
assert train_ids.intersection(test_ids).empty
assert risk.loc[train_ids].value_counts(sort=False).tolist() == [80, 284, 155]
assert risk.loc[test_ids].value_counts(sort=False).tolist() == [20, 71, 39]
# Verify the deterministic holdout positions for the five zero final grades.
assert np.flatnonzero(y_test.to_numpy() == 0).tolist() == [20, 47, 67, 79, 111]

print(f"Dataset: {len(raw)} students | train: {len(train_ids)} | holdout: {len(test_ids)}")
print("Source:", data_source)
print("Dataset SHA-256:", hashlib.sha256(data_bytes).hexdigest())
print("scikit-learn version:", sklearn.__version__)


# 2. Define the inputs and preprocessing


# Classification and clustering included absences in their early feature sets.
# These regression tracks use only inputs known by their prediction cutoff.
# The dataset gives an undated absence total that could include later absences.
# Only absences recorded by the prediction date would be suitable for these tracks.
early = raw.drop(columns=[TARGET, "G1", "G2", "absences"])
midterm = early.assign(
    G1=raw["G1"],
    G2=raw["G2"],
    grade_mean=(raw["G1"] + raw["G2"]) / 2,
    grade_trend=raw["G2"] - raw["G1"],
    G2_zero=raw["G2"].eq(0).astype(int),
)
tracks = {"A": early, "B": midterm}
assert set(midterm) - set(early) == {"G1", "G2", "grade_mean", "grade_trend", "G2_zero"}


def build_pipeline(features, regressor):
    categorical = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = features.columns.difference(categorical, sort=False).tolist()
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    return Pipeline([("preprocess", preprocessing), ("model", regressor)])


for track, features in tracks.items():
    print(f"Track {track}: {features.shape[1]} input columns")


# 3. Compare and tune the regressors on the training set


estimator_specs = {
    "Mean-grade baseline": (DummyRegressor(strategy="mean"), {}),
    "Ridge Regression": (Ridge(), {"model__alpha": [0.1, 1, 10, 50, 100]}),
    "Random Forest Regressor": (
        RandomForestRegressor(n_estimators=120, random_state=SEED, n_jobs=1),
        [
            {"model__max_depth": [4, 8], "model__min_samples_leaf": [4, 12]},
            {"model__max_depth": [None], "model__min_samples_leaf": [4, 12]},
        ],
    ),
    "Gradient Boosting Regressor": (
        GradientBoostingRegressor(n_estimators=120, random_state=SEED),
        {
            "model__max_depth": [1, 2, 3],
            "model__learning_rate": [0.03, 0.07],
            "model__min_samples_leaf": [8],
        },
    ),
}
scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
cv_splits = list(cv.split(np.zeros(len(y_train)), risk.loc[train_ids]))
cv_rows, searches, selected = [], {}, {}

for track, features in tracks.items():
    X_train = features.loc[train_ids]
    for name, (regressor, parameters) in estimator_specs.items():
        search = GridSearchCV(
            build_pipeline(X_train, clone(regressor)),
            parameters,
            scoring=scoring,
            refit="rmse",
            cv=cv_splits,
            n_jobs=2,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        searches[track, name] = search
        results, row = search.cv_results_, search.best_index_
        cv_rows.append({
            "Track": track,
            "Model": name,
            "CV RMSE": -search.best_score_,
            "RMSE fold SD": results["std_test_rmse"][row],
            "CV MAE": -results["mean_test_mae"][row],
            "CV R²": results["mean_test_r2"][row],
            "Parameters": {key.removeprefix("model__"): value for key, value in search.best_params_.items()},
        })

    selected[track] = max(
        (name for name in estimator_specs if name != "Mean-grade baseline"),
        key=lambda name: searches[track, name].best_score_,
    )
    print(f"Track {track} selected from training CV: {selected[track]}")

g2_cv = [
    (
        mean_squared_error(y_train.iloc[valid], raw.loc[train_ids[valid], "G2"]) ** 0.5,
        mean_absolute_error(y_train.iloc[valid], raw.loc[train_ids[valid], "G2"]),
        r2_score(y_train.iloc[valid], raw.loc[train_ids[valid], "G2"]),
    )
    for _, valid in cv_splits
]
rmse, mae, r2 = np.asarray(g2_cv).T
cv_rows.append({
    "Track": "B", "Model": "G2 passthrough benchmark", "CV RMSE": rmse.mean(),
    "RMSE fold SD": rmse.std(), "CV MAE": mae.mean(), "CV R²": r2.mean(), "Parameters": {},
})
cv_table = pd.DataFrame(cv_rows).sort_values(["Track", "CV RMSE"], ignore_index=True)
display(cv_table.round(3))


# 4. Evaluate the chosen models on the holdout


def scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R²": r2_score(actual, predicted),
    }


test_rows = []
predictions = pd.DataFrame({"Actual G3": y_test}).rename_axis("Source row")
for track, chosen in selected.items():
    X_test = tracks[track].loc[test_ids]
    for model_name in ("Mean-grade baseline", chosen):
        predicted = searches[track, model_name].predict(X_test)
        role = "Selected regressor" if model_name == chosen else "Baseline"
        test_rows.append({"Track": track, "Role": role, "Model": model_name, **scores(y_test, predicted)})
        if role == "Selected regressor":
            predictions[f"Track {track} prediction"] = predicted
            predictions[f"Track {track} error"] = predicted - y_test.to_numpy()

g2_test = raw.loc[test_ids, "G2"]
g2_scores = scores(y_test, g2_test)
test_rows.append({
    "Track": "B", "Role": "Benchmark", "Model": "G2 passthrough benchmark",
    **g2_scores,
})
test_table = pd.DataFrame(test_rows)
display(test_table.round(3))

final_rows = test_table[test_table["Role"].eq("Selected regressor")].set_index("Track")
for track, row in final_rows.iterrows():
    baseline_rmse = test_table.loc[
        test_table["Track"].eq(track) & test_table["Role"].eq("Baseline"), "RMSE"
    ].iloc[0]
    delta = baseline_rmse - row["RMSE"]
    print(f"Track {track} | {row['Model']} | MAE {row['MAE']:.3f} | RMSE {row['RMSE']:.3f} "
          f"| R² {row['R²']:.3f} | RMSE improvement over mean baseline {delta:+.3f}")
g2_rmse = g2_scores["RMSE"]
print(f"Track B RMSE improvement over using G2 directly: {g2_rmse - final_rows.loc['B', 'RMSE']:+.3f}")

track_b_mae = final_rows.loc["B", "MAE"]
g2_mae = g2_scores["MAE"]
exact_matches = sum(g2 == g3 for g2, g3 in zip(g2_test, y_test))
print(f"Track B holdout MAE: selected regressor {track_b_mae:.2f}; using G2 directly {g2_mae:.2f}.")
if g2_mae < track_b_mae:
    print(f"Using G2 directly was more accurate on this holdout. G2 already matched G3 for "
          f"{exact_matches} of {len(y_test)} students, and the model's adjustments increased MAE.")


# 5. Inspect model errors and feature importance


output_dir = Path("regression_results")
output_dir.mkdir(exist_ok=True)
colors = {"A": "#34669B", "B": "#17836C"}
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for row, track in enumerate(tracks):
    predicted = predictions[f"Track {track} prediction"]
    errors = predictions[f"Track {track} error"]
    axes[row, 0].scatter(y_test, predicted, s=22, alpha=0.60, color=colors[track])
    axes[row, 0].plot([0, 20], [0, 20], "--", linewidth=1, color="#6B7280")
    axes[row, 0].set(title=f"Track {track} · Actual vs. predicted", xlabel="Actual G3",
                     ylabel="Predicted G3", xlim=(-1, 21), ylim=(-1, 21))
    axes[row, 1].scatter(predicted, errors, s=22, alpha=0.60, color=colors[track])
    axes[row, 1].axhline(0, linestyle="--", linewidth=1, color="#6B7280")
    axes[row, 1].set(title=f"Track {track} · Residuals", xlabel="Predicted G3",
                     ylabel="Predicted G3 − actual G3")
    for ax in axes[row]:
        ax.grid(alpha=0.16)

fig.savefig(output_dir / "prediction_diagnostics.png", dpi=150)
plt.close(fig)

bands = pd.cut(y_test, bins=[-1, 0, 9, 13, 20], labels=["0", "1–9", "10–13", "14–20"])
band_tables = []
for track in tracks:
    errors = predictions[f"Track {track} error"]
    by_band = pd.DataFrame({"Actual G3 band": bands, "Error": errors, "Absolute error": errors.abs()})
    summary = by_band.groupby("Actual G3 band", observed=True).agg(
        Students=("Error", "size"), MAE=("Absolute error", "mean"), Mean_error=("Error", "mean")
    ).reset_index()
    band_tables.append(summary.assign(Track=track))
band_table = pd.concat(band_tables, ignore_index=True)
display(band_table[["Track", "Actual G3 band", "Students", "MAE", "Mean_error"]].round(3))


importance_tables = []
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
for ax, track in zip(axes, tracks):
    X_test = tracks[track].loc[test_ids]
    model = searches[track, selected[track]].best_estimator_
    importance = permutation_importance(
        model, X_test, y_test, scoring="neg_root_mean_squared_error",
        n_repeats=10, random_state=SEED, n_jobs=2,
    )
    ranked = pd.DataFrame({
        "Track": track, "Feature": X_test.columns,
        "RMSE increase": importance.importances_mean, "Repeat SD": importance.importances_std,
    }).sort_values("RMSE increase", ascending=False)
    importance_tables.append(ranked)
    top = ranked.head(8).iloc[::-1]
    ax.barh(top["Feature"], top["RMSE increase"], xerr=top["Repeat SD"], color=colors[track], alpha=0.88)
    ax.axvline(0, linewidth=1, color="#6B7280")
    ax.set(title=f"Track {track} · Permutation importance", xlabel="Increase in RMSE after shuffling")
fig.savefig(output_dir / "permutation_importance.png", dpi=150)
plt.close(fig)


# 6. Export the trained pipelines and results


cv_table.to_csv(output_dir / "cv_results.csv", index=False)
test_table.to_csv(output_dir / "holdout_metrics.csv", index=False)
predictions.to_csv(output_dir / "holdout_predictions.csv")
band_table.to_csv(output_dir / "error_by_grade_band.csv", index=False)
pd.concat(importance_tables, ignore_index=True).to_csv(output_dir / "permutation_importance.csv", index=False)

for track, chosen in selected.items():
    features = tracks[track]
    fitted = searches[track, chosen].best_estimator_
    model_path = output_dir / f"regression_track_{track}.joblib"
    joblib.dump({
        "pipeline": fitted,
        "model_name": chosen,
        "features": features.columns.tolist(),
        "target": TARGET,
        "grade_scale": [0, 20],
        "sklearn_version": sklearn.__version__,
        "derived_features": ({
            "grade_mean": "(G1 + G2) / 2",
            "grade_trend": "G2 - G1",
            "G2_zero": "int(G2 == 0)",
        } if track == "B" else {}),
    }, model_path)
    restored = joblib.load(model_path)
    example_input = features.loc[test_ids, restored["features"]]
    np.testing.assert_allclose(restored["pipeline"].predict(example_input), predictions[f"Track {track} prediction"])
    print(f"{model_path.name}: reload verified")

metadata = {
    "dataset": DATA_FILE,
    "dataset_source": data_source,
    "dataset_sha256": hashlib.sha256(data_bytes).hexdigest(),
    "target": TARGET,
    "seed": SEED,
    "selection_metric": "lowest repeated training-CV RMSE",
    "selected_models": selected,
    "test_metrics": test_table.to_dict(orient="records"),
    "sklearn_version": sklearn.__version__,
}
(output_dir / "model_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
archive_path = shutil.make_archive("regression_results", "zip", root_dir=output_dir)
print("Exported:", Path(archive_path).name)


# 7. Interpretation and limitations
