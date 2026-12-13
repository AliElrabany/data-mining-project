# %% [markdown]
# # Project 3 · Student Academic Performance & Risk Analysis
# ## Member 5 – Clustering & Feature Selection | AIE323
#
# **Objectives**
# 1. **Feature selection** – find which of the student attributes actually carry information about the final grade `G3`, using filter, embedded and wrapper methods, and check that a smaller feature set keeps the regression accuracy.
# 2. **Clustering** – segment students into groups with similar profiles (unsupervised) and describe each group, including its academic-risk level.
#
# **Leakage rules (same as the regression notebook).** Same data file, same `SEED = 42`, same stratified 519 / 130 train–holdout split. Every selector, scaler, imputer, PCA and clustering model is fitted on the **519 training students only**; the 130 holdout students are only transformed / assigned afterwards. Inside cross-validation the feature selector is part of the pipeline, so it is re-fitted on each training fold.
#
# Two feature tracks are used, exactly as in the regression work:
# * **Track A (early)** – background, family and behaviour attributes only (no grades, no absences).
# * **Track B (mid-term)** – Track A + `G1`, `G2`, `grade_mean`, `grade_trend`, `G2_zero`.
#
# Run: `python aie323_clustering_feature_selection.py` (needs `student-por.csv` next to it). Outputs go to `clustering_fs_results/`.

# %%
from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest,
                                       f_regression, mutual_info_regression)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LassoCV, Ridge
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, mean_absolute_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

SEED = 42
TARGET = "G3"
DATA_FILE = "student-por.csv"
OUT = Path("clustering_fs_results")
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ### 1. Load the data and rebuild the identical split

# %%
raw = pd.read_csv(DATA_FILE, sep=";")
assert raw.shape == (649, 33), "Expected the original UCI student-por.csv"
y = raw[TARGET]
risk = pd.cut(y, bins=[-1, 9, 13, 20], labels=["High", "Medium", "Low"])
train_ids, test_ids = train_test_split(raw.index, test_size=0.20, random_state=SEED, stratify=risk)
y_train, y_test = y.loc[train_ids], y.loc[test_ids]
assert len(train_ids) == 519 and len(test_ids) == 130

early = raw.drop(columns=[TARGET, "G1", "G2", "absences"])
midterm = early.assign(
    G1=raw["G1"], G2=raw["G2"],
    grade_mean=(raw["G1"] + raw["G2"]) / 2,
    grade_trend=raw["G2"] - raw["G1"],
    G2_zero=raw["G2"].eq(0).astype(int),
)
tracks = {"A": early, "B": midterm}
print(f"train={len(train_ids)}  holdout={len(test_ids)}  | Track A: {early.shape[1]} cols, Track B: {midterm.shape[1]} cols")


def make_preprocessor(features):
    categorical = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in features.columns if c not in categorical]
    return ColumnTransformer([
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], verbose_feature_names_out=False)


def clean_names(names):
    return [n.replace("numeric__", "").replace("categorical__", "") for n in names]


# Preprocess (fit on train only) -> numeric matrices with readable column names
Xs, names, prep = {}, {}, {}
for t, feats in tracks.items():
    prep[t] = make_preprocessor(feats[feats.columns]).fit(feats.loc[train_ids])
    names[t] = clean_names(prep[t].get_feature_names_out())
    Xs[t] = {
        "train": pd.DataFrame(prep[t].transform(feats.loc[train_ids]), columns=names[t], index=train_ids),
        "test": pd.DataFrame(prep[t].transform(feats.loc[test_ids]), columns=names[t], index=test_ids),
    }
    print(f"Track {t}: {len(names[t])} features after one-hot encoding")

# %% [markdown]
# ---
# # Part I – Feature Selection
#
# Four selectors, one from each family, all fitted on the training set only:
#
# | Family | Method | Idea |
# |---|---|---|
# | Filter | **F-test** (`f_regression`) | linear relationship with `G3` |
# | Filter | **Mutual information** | any (also non-linear) dependence on `G3` |
# | Embedded | **Lasso (L1)** | coefficients shrunk to exactly zero |
# | Embedded | **Random-forest importance** | split-based importance |
# | Wrapper | **RFE (Ridge)** | recursively drop the weakest feature |
#
# ### 2. Feature rankings

# %%
def rank_features(Xtr, ytr, cols):
    """Return a DataFrame: one score column and one rank column per method (rank 1 = best)."""
    f_score = f_regression(Xtr, ytr)[0]
    mi = mutual_info_regression(Xtr, ytr, random_state=SEED)
    lasso = LassoCV(cv=5, random_state=SEED, max_iter=20000).fit(Xtr, ytr)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=4, random_state=SEED, n_jobs=1).fit(Xtr, ytr)
    rfe = RFE(Ridge(alpha=10), n_features_to_select=1, step=1).fit(Xtr, ytr)  # ranking_ is 1..n
    df = pd.DataFrame({
        "F-test": f_score, "Mutual info": mi, "Lasso |coef|": np.abs(lasso.coef_),
        "RF importance": rf.feature_importances_,
    }, index=cols)
    ranks = df.rank(ascending=False, method="min")
    ranks["RFE rank"] = rfe.ranking_
    ranks.columns = [c if c == "RFE rank" else c + " rank" for c in ranks.columns]
    out = df.join(ranks)
    out["RFE rank"] = rfe.ranking_
    out["Mean rank"] = ranks.mean(axis=1)
    out["Lasso kept"] = lasso.coef_ != 0
    return out.sort_values("Mean rank"), lasso.alpha_


rankings, lasso_alpha = {}, {}
for t in tracks:
    rankings[t], lasso_alpha[t] = rank_features(Xs[t]["train"], y_train, names[t])
    rankings[t].to_csv(OUT / f"feature_ranking_track_{t}.csv", index_label="Feature")
    print(f"\nTrack {t} – top 12 by consensus (mean rank over 5 methods); Lasso alpha = {lasso_alpha[t]:.4f}, "
          f"Lasso keeps {int(rankings[t]['Lasso kept'].sum())}/{len(names[t])}")
    print(rankings[t][["F-test rank", "Mutual info rank", "Lasso |coef| rank", "RF importance rank",
                       "RFE rank", "Mean rank"]].head(12).round(1).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, t in zip(axes, tracks):
    top = rankings[t].head(15).iloc[::-1]
    ax.barh(top.index, 1 / top["Mean rank"], color="#3b6ea5" if t == "A" else "#c0504d")
    ax.set_title(f"Track {t} – consensus importance (1 / mean rank)")
    ax.set_xlabel("higher = more consistently important")
plt.tight_layout()
plt.savefig(OUT / "feature_ranking.png", dpi=150)
plt.close()

# %% [markdown]
# ### 3. How many features are enough? (selector inside cross-validation)
#
# For each selector and each `k` we build `Pipeline([selector(k), Ridge])` on the **raw preprocessed training matrix** and measure repeated stratified 5×2 CV RMSE. Because the selector sits inside the pipeline it is refitted on every training fold, so the CV error is not optimistic. The baseline is Ridge on all features.

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
cv_splits = list(cv.split(np.zeros(len(y_train)), risk.loc[train_ids]))


def selector_for(method, k):
    if method == "F-test":
        return SelectKBest(f_regression, k=k)
    if method == "Mutual info":
        return SelectKBest(lambda X, y: mutual_info_regression(X, y, random_state=SEED), k=k)
    if method == "Lasso":
        return SelectFromModel(Lasso(alpha=0.05, max_iter=20000), max_features=k, threshold=-np.inf)
    if method == "RF importance":
        return SelectFromModel(RandomForestRegressor(n_estimators=100, min_samples_leaf=4, random_state=SEED, n_jobs=1),
                               max_features=k, threshold=-np.inf)
    if method == "RFE (Ridge)":
        return RFE(Ridge(alpha=10), n_features_to_select=k, step=0.2)
    raise ValueError(method)


methods = ["F-test", "Mutual info", "Lasso", "RF importance", "RFE (Ridge)"]
k_grid = {"A": [3, 5, 8, 12, 16, 20, 25, 30, 40], "B": [2, 3, 4, 5, 6, 8, 10, 15, 20, 30]}
sweep_rows, baseline_cv = [], {}
for t in tracks:
    Xtr = Xs[t]["train"]
    base = -cross_val_score(Ridge(alpha=10), Xtr, y_train, cv=cv_splits, scoring="neg_root_mean_squared_error")
    baseline_cv[t] = (base.mean(), base.std())
    for m in methods:
        for k in k_grid[t]:
            if k >= Xtr.shape[1]:
                continue
            pipe = Pipeline([("select", selector_for(m, k)), ("ridge", Ridge(alpha=10))])
            sc = -cross_val_score(pipe, Xtr, y_train, cv=cv_splits, scoring="neg_root_mean_squared_error")
            sweep_rows.append({"Track": t, "Method": m, "k": k, "CV RMSE": sc.mean(), "SD": sc.std()})
    print(f"Track {t}: all {Xtr.shape[1]} features -> CV RMSE {baseline_cv[t][0]:.3f}")
sweep = pd.DataFrame(sweep_rows)
sweep.to_csv(OUT / "feature_selection_cv_sweep.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, t in zip(axes, tracks):
    for m in methods:
        s = sweep[(sweep.Track == t) & (sweep.Method == m)]
        ax.plot(s.k, s["CV RMSE"], marker="o", ms=4, label=m)
    ax.axhline(baseline_cv[t][0], color="k", ls="--", lw=1, label=f"all {Xs[t]['train'].shape[1]} features")
    ax.set_title(f"Track {t}: CV RMSE vs number of selected features")
    ax.set_xlabel("k (selected features)")
    ax.set_ylabel("CV RMSE (grade points)")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "feature_selection_cv_curve.png", dpi=150)
plt.close()

# %% [markdown]
# ### 4. Choose the final feature subset
#
# **Rule:** for each track take the smallest `k` whose CV RMSE is within **one standard error** of the best (method, k) result – the usual "parsimonious" choice. The final subset is then the top-`k` features of the best method, fitted on the training set.

# %%
final_sel, summary_rows = {}, []
for t in tracks:
    s = sweep[sweep.Track == t]
    best = s.loc[s["CV RMSE"].idxmin()]
    se = best["SD"] / np.sqrt(len(cv_splits))
    ok = s[s["CV RMSE"] <= best["CV RMSE"] + se]
    pick = ok.sort_values(["k", "CV RMSE"]).iloc[0]
    sel = selector_for(pick.Method, int(pick.k)).fit(Xs[t]["train"], y_train)
    chosen = [c for c, m in zip(names[t], sel.get_support()) if m]
    final_sel[t] = chosen
    print(f"Track {t}: best = {best.Method} k={int(best.k)} (CV RMSE {best['CV RMSE']:.3f}); "
          f"parsimonious pick = {pick.Method} k={int(pick.k)} (CV RMSE {pick['CV RMSE']:.3f})")
    print("   selected:", chosen)
    summary_rows.append({"Track": t, "Method": pick.Method, "k": int(pick.k), "CV RMSE": pick["CV RMSE"],
                         "All-feature CV RMSE": baseline_cv[t][0]})

# %% [markdown]
# ### 5. Holdout check – does the smaller feature set lose accuracy?
#
# Ridge (α = 10) is refitted on the training set using (a) all features and (b) the selected subset, and scored once on the 130 holdout students.

# %%
holdout_rows = []
for t in tracks:
    for label, cols in [("All features", names[t]), ("Selected subset", final_sel[t])]:
        mdl = Ridge(alpha=10).fit(Xs[t]["train"][cols], y_train)
        pred = mdl.predict(Xs[t]["test"][cols])
        holdout_rows.append({
            "Track": t, "Feature set": label, "n features": len(cols),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R²": r2_score(y_test, pred),
        })
holdout_fs = pd.DataFrame(holdout_rows)
holdout_fs.to_csv(OUT / "feature_selection_holdout.csv", index=False)
print(holdout_fs.round(3).to_string(index=False))
pd.DataFrame(summary_rows).to_csv(OUT / "feature_selection_choice.csv", index=False)
json.dump(final_sel, open(OUT / "selected_features.json", "w"), indent=2)

# %% [markdown]
# ---
# # Part II – Clustering
#
# Goal: discover natural student segments **without using the grade**, then check afterwards whether the segments differ in `G3` / risk level (external validation).
#
# * **Which data?** Two views, both fitted on the training students:
#   * **View 1 – Early profile:** all Track A features (no grades).
#   * **View 2 – Selected features:** the Part I Track A selection. The parsimonious subset is only 5 features, so the **top-12 consensus features** are used instead (rule in section 6) to give clustering enough dimensions.
#   * **View 3 – Academic profile:** `G1`, `G2`, `absences`, `studytime`, `failures`, `Medu`, `Fedu`, `goout`, `Dalc`, `Walc`, `health` – numeric behaviour + performance (clusters here *do* contain grades, so they are descriptive, not predictive).
# * **Which `k`?** Elbow (inertia), silhouette, Davies–Bouldin, Calinski–Harabasz for k = 2…8.
# * **Which algorithm?** K-Means, Ward hierarchical, Gaussian mixture, DBSCAN.
#
# ### 6. Build the clustering views

# %%
# View 2 uses Part I's selection for Track A; fall back to top-12 consensus if a selected set is tiny
sel_A = final_sel["A"] if len(final_sel["A"]) >= 6 else rankings["A"].index[:12].tolist()
acad_num = ["G1", "G2", "absences", "studytime", "failures", "Medu", "Fedu", "goout", "Dalc", "Walc", "health"]
acad_prep = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]).fit(raw.loc[train_ids, acad_num])

views = {
    "View 1: early profile (all Track A)": (Xs["A"]["train"].values, Xs["A"]["test"].values),
    "View 2: selected features (Track A)": (Xs["A"]["train"][sel_A].values, Xs["A"]["test"][sel_A].values),
    "View 3: academic profile (numeric)": (acad_prep.transform(raw.loc[train_ids, acad_num]),
                                            acad_prep.transform(raw.loc[test_ids, acad_num])),
}
for v, (a, b) in views.items():
    print(f"{v}: train {a.shape}, holdout {b.shape}")

# %% [markdown]
# ### 7. Choosing k (K-Means) for each view

# %%
ks = range(2, 9)
k_rows = []
for v, (Xtr, _) in views.items():
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xtr)
        k_rows.append({"View": v, "k": k, "Inertia": km.inertia_,
                       "Silhouette": silhouette_score(Xtr, km.labels_),
                       "Davies-Bouldin": davies_bouldin_score(Xtr, km.labels_),
                       "Calinski-Harabasz": calinski_harabasz_score(Xtr, km.labels_)})
kdf = pd.DataFrame(k_rows)
kdf.to_csv(OUT / "kmeans_k_selection.csv", index=False)

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for r, v in enumerate(views):
    s = kdf[kdf.View == v]
    for c, (col, good) in enumerate([("Inertia", "elbow"), ("Silhouette", "higher"), ("Davies-Bouldin", "lower")]):
        ax = axes[r, c]
        ax.plot(s.k, s[col], marker="o")
        ax.set_title(f"{v.split(':')[0]} – {col} ({good})", fontsize=9)
        ax.set_xlabel("k")
plt.tight_layout()
plt.savefig(OUT / "kmeans_k_selection.png", dpi=150)
plt.close()
print(kdf.pivot(index="k", columns="View", values="Silhouette").round(3).to_string())

# %% [markdown]
# ### 8. Compare algorithms
#
# For each view we fit every algorithm with k = 3 (the number of risk levels; also a sensible elbow/silhouette compromise – see the table above) and compare internal quality (silhouette) and agreement with the grade-based risk groups (adjusted Rand index, only for reporting – never used to fit). DBSCAN chooses its own number of groups; `eps` is set from the 5-nearest-neighbour distance.

# %%
K = 3
risk_train = risk.loc[train_ids].astype(str).values
algo_rows, fitted = [], {}
for v, (Xtr, Xte) in views.items():
    nn_dist = np.sort(np.linalg.norm(Xtr[:, None, :] - Xtr[None, :, :], axis=2), axis=1)[:, 5]
    eps = float(np.percentile(nn_dist, 75))
    models = {
        "K-Means": KMeans(n_clusters=K, n_init=20, random_state=SEED),
        "Ward hierarchical": AgglomerativeClustering(n_clusters=K, linkage="ward"),
        "Gaussian mixture": GaussianMixture(n_components=K, covariance_type="diag", random_state=SEED, n_init=5),
        "DBSCAN": DBSCAN(eps=eps, min_samples=5),
    }
    for name, mdl in models.items():
        lab = mdl.fit_predict(Xtr)
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        mask = lab != -1
        sil = silhouette_score(Xtr[mask], lab[mask]) if n_cl >= 2 and mask.sum() > n_cl else np.nan
        algo_rows.append({"View": v, "Algorithm": name, "Clusters": n_cl, "Noise %": 100 * (~mask).mean(),
                          "Silhouette": sil, "ARI vs risk": adjusted_rand_score(risk_train, lab),
                          "G3 ANOVA p": (stats.f_oneway(*[y_train.values[lab == c] for c in set(lab) if c != -1]).pvalue
                                         if n_cl >= 2 else np.nan)})
        fitted[v, name] = (mdl, lab)
algo = pd.DataFrame(algo_rows)
algo.to_csv(OUT / "algorithm_comparison.csv", index=False)
print(algo.round(3).to_string(index=False))

# %% [markdown]
# ### 9. Final clustering and profiling
#
# K-Means (k = 3) is used as the final model on each view: it is stable, supports assigning new students (`predict`), and is the natural companion of the deployment step. Clusters are **profiled on the training set** and the holdout students are then assigned to the nearest centroid to confirm the segments carry over.

# %%
final = {}
profile_cols_num = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
                    "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]
for v, (Xtr, Xte) in views.items():
    km = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Xtr)
    # order clusters by mean G3 so labels are interpretable (0 = lowest grades) – labels only, no refit
    order = pd.Series(y_train.values).groupby(km.labels_).mean().sort_values().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    tr_lab = np.array([remap[c] for c in km.labels_])
    te_lab = np.array([remap[c] for c in km.predict(Xte)])
    final[v] = {"model": km, "train": tr_lab, "test": te_lab, "remap": remap}

summary = []
for v, d in final.items():
    tr = pd.DataFrame({"cluster": d["train"], "G3": y_train.values, "risk": risk.loc[train_ids].astype(str).values})
    te = pd.DataFrame({"cluster": d["test"], "G3": y_test.values, "risk": risk.loc[test_ids].astype(str).values})
    eta2 = lambda df: (df.groupby("cluster").G3.apply(lambda s: len(s) * (s.mean() - df.G3.mean()) ** 2).sum()
                       / ((df.G3 - df.G3.mean()) ** 2).sum())
    print(f"\n=== {v} ===")
    print(f"silhouette(train) = {silhouette_score(views[v][0], d['train']):.3f} | "
          f"G3 variance explained by cluster (eta²): train {eta2(tr):.3f}, holdout {eta2(te):.3f}")
    tab = pd.concat([
        tr.groupby("cluster").agg(n=("G3", "size"), mean_G3=("G3", "mean"), sd_G3=("G3", "std")),
        pd.crosstab(tr.cluster, tr.risk, normalize="index").reindex(columns=["High", "Medium", "Low"]).mul(100).add_prefix("%risk_"),
        te.groupby("cluster").agg(n_holdout=("G3", "size"), mean_G3_holdout=("G3", "mean")),
    ], axis=1)
    print(tab.round(2).to_string())
    summary.append({"View": v, "silhouette": silhouette_score(views[v][0], d["train"]),
                    "eta2_train": eta2(tr), "eta2_holdout": eta2(te),
                    "ANOVA p (train)": stats.f_oneway(*[tr.G3[tr.cluster == c] for c in range(K)]).pvalue})
    tab.to_csv(OUT / f"cluster_summary_{v.split(':')[0].replace(' ', '').lower()}.csv")
pd.DataFrame(summary).to_csv(OUT / "final_cluster_quality.csv", index=False)

# %% [markdown]
# ### 10. Cluster profiles (mean of the raw attributes, training students)

# %%
for v, d in final.items():
    prof = raw.loc[train_ids, profile_cols_num].assign(cluster=d["train"]).groupby("cluster").mean()
    cat_cols = ["higher", "schoolsup", "internet", "school", "sex", "address", "romantic"]
    cats = pd.concat([pd.crosstab(raw.loc[train_ids, c], d["train"], normalize="columns").loc[val].mul(100).rename(f"%{c}={val}")
                      for c, val in [("higher", "yes"), ("school", "MS"), ("sex", "M"), ("address", "R"),
                                     ("internet", "yes"), ("romantic", "yes")]], axis=1)
    full = prof.join(cats)
    full.round(2).to_csv(OUT / f"cluster_profile_{v.split(':')[0].replace(' ', '').lower()}.csv")
    print(f"\n=== {v} ===")
    print(full.round(2).T.to_string())

# Heat-map of standardised profile differences (View 1 & 3)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
for ax, (v, d) in zip(axes, final.items()):
    prof = raw.loc[train_ids, profile_cols_num].assign(cluster=d["train"]).groupby("cluster").mean()
    z = (prof - raw.loc[train_ids, profile_cols_num].mean()) / raw.loc[train_ids, profile_cols_num].std()
    im = ax.imshow(z.T.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(K)); ax.set_xticklabels([f"C{i}" for i in range(K)])
    ax.set_yticks(range(len(profile_cols_num))); ax.set_yticklabels(profile_cols_num, fontsize=8)
    ax.set_title(v, fontsize=9)
plt.colorbar(im, ax=axes, shrink=0.8, label="z-score vs all students")
plt.savefig(OUT / "cluster_profile_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# %% [markdown]
# ### 11. Visualise the clusters (PCA projection, train + holdout)

# %%
colors = ["#c0504d", "#e6a23c", "#3b8f5e"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, (v, (Xtr, Xte)) in zip(axes, views.items()):
    pca = PCA(n_components=2, random_state=SEED).fit(Xtr)
    P, Q = pca.transform(Xtr), pca.transform(Xte)
    d = final[v]
    for c in range(K):
        ax.scatter(*P[d["train"] == c].T, s=14, alpha=.55, color=colors[c], label=f"C{c} (train)")
        ax.scatter(*Q[d["test"] == c].T, s=40, marker="^", edgecolor="k", lw=.5, color=colors[c])
    ax.set_title(f"{v}\nPC1+PC2 = {pca.explained_variance_ratio_.sum():.0%} variance", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "cluster_pca.png", dpi=150)
plt.close()

# G3 distribution per cluster
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (v, d) in zip(axes, final.items()):
    ax.boxplot([y_train.values[d["train"] == c] for c in range(K)], tick_labels=[f"C{c}" for c in range(K)],
               patch_artist=True, boxprops=dict(facecolor="#dbe7f3"))
    ax.set_title(v, fontsize=9); ax.set_ylabel("G3")
plt.tight_layout()
plt.savefig(OUT / "cluster_g3_boxplots.png", dpi=150)
plt.close()

# %% [markdown]
# ### 12. Stability check
# Re-run K-Means on 20 bootstrap resamples of the training students and compare each solution with the reference labels (adjusted Rand index). Values near 1 = stable segmentation.

# %%
rng = np.random.default_rng(SEED)
stab = []
for v, (Xtr, _) in views.items():
    ref = final[v]["model"].labels_
    aris = []
    for _ in range(20):
        idx = rng.choice(len(Xtr), len(Xtr), replace=True)
        km_b = KMeans(n_clusters=K, n_init=10, random_state=int(rng.integers(1e6))).fit(Xtr[idx])
        aris.append(adjusted_rand_score(ref, km_b.predict(Xtr)))
    stab.append({"View": v, "Mean ARI": np.mean(aris), "SD": np.std(aris)})
stab = pd.DataFrame(stab)
stab.to_csv(OUT / "cluster_stability.csv", index=False)
print(stab.round(3).to_string(index=False))

# %% [markdown]
# ### 13. Export for the deployment step (Member 6)
# Saves the selected feature lists, the fitted preprocessing + K-Means models and cluster-to-risk labels so the app can (a) restrict inputs to the selected features and (b) assign a new student to a segment.

# %%
import joblib

artifact = {
    "seed": SEED, "k": K,
    "selected_features_track_A": final_sel["A"],
    "selected_features_track_B": final_sel["B"],
    "preprocessor_track_A": prep["A"],
    "view1_kmeans": final["View 1: early profile (all Track A)"]["model"],
    "view1_label_order": final["View 1: early profile (all Track A)"]["remap"],
}
joblib.dump(artifact, OUT / "clustering_feature_selection.joblib")
print("Saved:", sorted(p.name for p in OUT.iterdir()))
