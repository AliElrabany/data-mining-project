# %%
import warnings
warnings.filterwarnings('ignore')

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_validate,
                                     cross_val_predict, GridSearchCV, RandomizedSearchCV, learning_curve)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, confusion_matrix, classification_report,
                             make_scorer, precision_recall_curve, fbeta_score)
from sklearn.inspection import permutation_importance

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

SEED = 42
pd.set_option('display.max_columns', 60)
pd.set_option('display.width', 140)
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.titleweight'] = 'bold'

print("Setup complete. Random seed:", SEED, "| imbalanced-learn available:", HAS_IMBLEARN)

# %%
P = 'processed'
cfg = json.load(open(f'{P}/feature_config.json'))

XA_train = pd.read_csv(f'{P}/X_train_trackA.csv')
XA_test = pd.read_csv(f'{P}/X_test_trackA.csv')
XB_train = pd.read_csv(f'{P}/X_train_trackB.csv')
XB_test = pd.read_csv(f'{P}/X_test_trackB.csv')
ytr = pd.read_csv(f'{P}/y_train.csv')
yte = pd.read_csv(f'{P}/y_test.csv')

CLASSES = ['High Risk', 'Medium Risk', 'Low Risk']        # ordered from worst to best outcome
y3_train, y3_test = ytr['Risk_Category'], yte['Risk_Category']
yb_train, yb_test = ytr['at_risk_fail'], yte['at_risk_fail']

# Sanity checks: the files must be aligned and clean before any modeling
assert len(XA_train) == len(XB_train) == len(ytr) and len(XA_test) == len(XB_test) == len(yte)
assert list(XA_train.columns) == cfg['track_A_columns'] and list(XB_train.columns) == cfg['track_B_columns']
assert not any(c in XA_train.columns for c in ['G1', 'G2', 'G3', 'grade_trend', 'grade_mean', 'G2_zero'])
assert XA_train.isnull().sum().sum() == 0 and XB_train.isnull().sum().sum() == 0

print(f"Track A: train {XA_train.shape} | test {XA_test.shape}")
print(f"Track B: train {XB_train.shape} | test {XB_test.shape}")
print("\nTraining class counts:", y3_train.value_counts().reindex(CLASSES).to_dict())
print("Test class counts:    ", y3_test.value_counts().reindex(CLASSES).to_dict())
print("Binary failing flag (G3 < 10) positives:", int(yb_train.sum()), "train |", int(yb_test.sum()), "test")
print("Selected features -> Track A:", len(cfg['track_A_selected']['features']), "| Track B:", len(cfg['track_B_selected']['features']))

# %%
# Four candidate feature sets: 2 tracks x (full, selected in Part 2)
FEATURE_SETS = {
    'A_full': (XA_train, XA_test),
    'A_selected': (XA_train[cfg['track_A_selected']['features']], XA_test[cfg['track_A_selected']['features']]),
    'B_full': (XB_train, XB_test),
    'B_selected': (XB_train[cfg['track_B_selected']['features']], XB_test[cfg['track_B_selected']['features']]),
}
for name, (tr, te) in FEATURE_SETS.items():
    print(f"{name:<11} -> {tr.shape[1]:>2} features")

# Evaluation helpers
def recall_high(y_true, y_pred):
    return recall_score(y_true, y_pred, labels=['High Risk'], average=None, zero_division=0)[0]

SCORING = {
    'accuracy': 'accuracy',
    'balanced_acc': 'balanced_accuracy',
    'macro_f1': 'f1_macro',
    'recall_high': make_scorer(recall_high),
    'roc_auc_ovr': 'roc_auc_ovr',
}
CV_COMPARE = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)   # 10 folds per model

def cv_summary(model, X, y, cv=CV_COMPARE):
    res = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    out = {k.replace('test_', ''): res[k].mean() for k in res if k.startswith('test_')}
    out['macro_f1_std'] = res['test_macro_f1'].std()
    return out

# %%
def base_models():
    return {
        'Majority baseline': DummyClassifier(strategy='most_frequent'),
        'Stratified random baseline': DummyClassifier(strategy='stratified', random_state=SEED),
        'Logistic Regression': LogisticRegression(max_iter=3000, class_weight='balanced'),
        'KNN (k=15)': KNeighborsClassifier(n_neighbors=15),
        'SVM (RBF)': SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=SEED),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, class_weight='balanced', random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=1),
        'Hist Gradient Boosting': HistGradientBoostingClassifier(class_weight='balanced', max_iter=150, learning_rate=0.05,
                                                                 max_depth=3, random_state=SEED),
    }

t0 = time.time()
rows = []
for fs_name, (Xtr, _) in FEATURE_SETS.items():
    for model_name, model in base_models().items():
        s = cv_summary(model, Xtr, y3_train)
        rows.append({'feature_set': fs_name, 'model': model_name, **s})
exp1 = pd.DataFrame(rows)
print(f"Experiment 1 finished in {time.time() - t0:.0f} s")

for track in ['A', 'B']:
    sub = exp1[exp1['feature_set'].str.startswith(track)]
    table = sub.pivot(index='model', columns='feature_set', values='macro_f1')
    table['best'] = table.max(axis=1)
    print(f"\n=== Track {track}: 10-fold CV macro-F1 (training set) ===")
    print(table.sort_values('best', ascending=False).round(3).to_string())

# %%
detail_cols = ['feature_set', 'model', 'accuracy', 'balanced_acc', 'macro_f1', 'macro_f1_std', 'recall_high', 'roc_auc_ovr']
print(exp1[~exp1['model'].str.contains('baseline')].sort_values(['feature_set', 'macro_f1'], ascending=[True, False])[detail_cols]
      .round(3).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, track in zip(axes, ['A', 'B']):
    sub = exp1[exp1['feature_set'].str.startswith(track)]
    order = sub.groupby('model')['macro_f1'].max().sort_values().index
    sns.barplot(data=sub, y='model', x='macro_f1', hue='feature_set', order=order, ax=ax, palette=['#4c72b0', '#dd8452'])
    ax.set_title(f"Track {'A (early warning)' if track == 'A' else 'B (mid-term, with G1/G2)'}: CV macro-F1")
    ax.set_xlabel('Mean 10-fold CV macro-F1')
    ax.set_ylabel('')
    ax.axvline(sub[sub['model'] == 'Majority baseline']['macro_f1'].iloc[0], color='crimson', linestyle='--', lw=1)
    ax.set_xlim(0, 1)
plt.tight_layout()
plt.show()

# %%
# Rule for choosing between the full and the Part-2 selected feature set (written before looking at the test set):
# keep the selected set only if its mean macro-F1 over the 6 real models is better by more than 0.01.
# The selected lists were fitted on the whole training set, so their CV scores are slightly optimistic; the rule is
# therefore conservative toward the full set.
real = exp1[~exp1['model'].str.contains('baseline')]
FS_CHOICE = {}
for track in ['A', 'B']:
    m_full = real[real['feature_set'] == f'{track}_full']['macro_f1'].mean()
    m_sel = real[real['feature_set'] == f'{track}_selected']['macro_f1'].mean()
    FS_CHOICE[track] = f'{track}_selected' if (m_sel - m_full) > 0.01 else f'{track}_full'
    print(f"Track {track}: mean macro-F1 full = {m_full:.3f} | selected = {m_sel:.3f} | difference = {m_sel - m_full:+.3f} -> use {FS_CHOICE[track]}")

# %%
# Imbalance handling: none vs class_weight='balanced' vs SMOTE (applied inside each training fold only)
def imbalance_variants():
    v = {
        'Logistic Regression': {
            'No handling': LogisticRegression(max_iter=3000),
            'class_weight': LogisticRegression(max_iter=3000, class_weight='balanced'),
        },
        'Random Forest': {
            'No handling': RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
            'class_weight': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=1),
        },
    }
    if HAS_IMBLEARN:
        v['Logistic Regression']['SMOTE (in folds)'] = ImbPipeline([('smote', SMOTE(random_state=SEED)),
                                                                    ('model', LogisticRegression(max_iter=3000))])
        v['Random Forest']['SMOTE (in folds)'] = ImbPipeline([('smote', SMOTE(random_state=SEED)),
                                                              ('model', RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))])
    return v

rows = []
for track in ['A', 'B']:
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    for model_name, variants in imbalance_variants().items():
        for strategy, model in variants.items():
            s = cv_summary(model, Xtr, y3_train)
            rows.append({'track': track, 'model': model_name, 'strategy': strategy, **s})
exp_imb = pd.DataFrame(rows)
print(exp_imb[['track', 'model', 'strategy', 'accuracy', 'balanced_acc', 'macro_f1', 'recall_high', 'macro_f1_std']]
      .round(3).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, metric, title in zip(axes, ['macro_f1', 'recall_high'], ['Macro-F1', 'Recall of the High Risk class']):
    sns.barplot(data=exp_imb, x='model', y=metric, hue='strategy', ax=ax,
                hue_order=[s for s in ['No handling', 'class_weight', 'SMOTE (in folds)'] if s in exp_imb['strategy'].unique()])
    ax.set_title(title + ' by imbalance strategy')
    ax.set_xlabel('')
    ax.set_ylabel('Mean 10-fold CV score')
    ax.set_ylim(0, 1)
    ax.legend(title='', fontsize=9)
plt.tight_layout()
plt.show()

# %%
CV_TUNE = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)   # different folds from Experiment 1

SEARCH = {
    'Logistic Regression': (LogisticRegression(max_iter=5000),
                            {'C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10], 'class_weight': ['balanced', None]}, 'grid'),
    'KNN': (KNeighborsClassifier(),
            {'n_neighbors': [5, 9, 15, 21, 31], 'weights': ['uniform', 'distance'], 'p': [1, 2]}, 'grid'),
    'SVM (RBF)': (SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=SEED),
                  {'C': [0.1, 0.3, 1, 3, 10, 30], 'gamma': ['scale', 0.003, 0.01, 0.03]}, 'grid'),
    'Decision Tree': (DecisionTreeClassifier(class_weight='balanced', random_state=SEED),
                      {'max_depth': [3, 4, 5, 6, 8], 'min_samples_leaf': [3, 5, 10, 20], 'criterion': ['gini', 'entropy']}, 'grid'),
    'Random Forest': (RandomForestClassifier(class_weight='balanced', random_state=SEED, n_jobs=1),
                      {'n_estimators': [200, 400], 'max_depth': [None, 4, 6, 10], 'min_samples_leaf': [1, 2, 5, 10],
                       'max_features': ['sqrt', 0.3, 0.5]}, 'random'),
    'Hist Gradient Boosting': (HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED),
                               {'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [2, 3, 4], 'max_iter': [80, 150, 250],
                                'min_samples_leaf': [10, 20, 40], 'l2_regularization': [0, 0.1, 1.0]}, 'random'),
}

def run_search(name, X, y, n_iter=15):
    est, grid, kind = SEARCH[name]
    if kind == 'grid':
        s = GridSearchCV(est, grid, scoring='f1_macro', cv=CV_TUNE, n_jobs=-1, refit=True)
    else:
        s = RandomizedSearchCV(est, grid, n_iter=n_iter, scoring='f1_macro', cv=CV_TUNE, n_jobs=-1, refit=True, random_state=SEED)
    return s.fit(X, y)

print("Search spaces defined for:", list(SEARCH))
print("Feature set used per track:", FS_CHOICE)

# %%
t0 = time.time()
tuned = {'A': {}, 'B': {}}
tune_rows = []
for track in ['A', 'B']:
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    for name in SEARCH:
        s = run_search(name, Xtr, y3_train)
        tuned[track][name] = s
        tune_rows.append({'track': track, 'model': name, 'best_cv_macro_f1': s.best_score_,
                          'best_params': s.best_params_})
    print(f"Track {track} done ({time.time() - t0:.0f} s elapsed)")

tune_df = pd.DataFrame(tune_rows)
for track in ['A', 'B']:
    print(f"\n=== Track {track}: best parameters found (5-fold CV macro-F1) ===")
    for _, r in tune_df[tune_df['track'] == track].sort_values('best_cv_macro_f1', ascending=False).iterrows():
        print(f"{r['model']:<24} {r['best_cv_macro_f1']:.3f}  {r['best_params']}")

# %%
# Compare default vs tuned macro-F1 (default values come from Experiment 1 on the same feature set).
name_map = {'KNN': 'KNN (k=15)'}
gain_rows = []
for track in ['A', 'B']:
    fs = FS_CHOICE[track]
    for name in SEARCH:
        default_name = name_map.get(name, name)
        d = exp1[(exp1['feature_set'] == fs) & (exp1['model'] == default_name)]['macro_f1'].iloc[0]
        t = tuned[track][name].best_score_
        gain_rows.append({'track': track, 'model': name, 'default_cv': d, 'tuned_cv': t, 'gain': t - d})
gain = pd.DataFrame(gain_rows)
print(gain.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for ax, track in zip(axes, ['A', 'B']):
    sub = gain[gain['track'] == track].set_index('model')[['default_cv', 'tuned_cv']]
    sub.plot(kind='bar', ax=ax, color=['#9aa7c7', '#4c72b0'])
    ax.set_title(f'Track {track}: default vs tuned CV macro-F1')
    ax.set_xlabel('')
    ax.set_ylabel('CV macro-F1')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=35)
plt.tight_layout()
plt.show()

# %%
# Soft-voting ensemble of the three best tuned models per track (a fourth family of approach)
ensembles = {}
ens_rows = []
for track in ['A', 'B']:
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    top3 = (tune_df[tune_df['track'] == track].sort_values('best_cv_macro_f1', ascending=False).head(3)['model'].tolist())
    members = [(n, clone(tuned[track][n].best_estimator_)) for n in top3]
    vote = VotingClassifier(estimators=members, voting='soft')
    res = cross_validate(vote, Xtr, y3_train, cv=CV_TUNE, scoring='f1_macro', n_jobs=-1)
    vote.fit(Xtr, y3_train)
    ensembles[track] = vote
    ens_rows.append({'track': track, 'members': ', '.join(top3), 'cv_macro_f1': res['test_score'].mean(), 'cv_std': res['test_score'].std()})
print(pd.DataFrame(ens_rows).round(3).to_string(index=False))

# %%
# Final model choice per track, using training CV only (the test set has not been touched yet).
# Rule: take the model with the best CV macro-F1; among all models within 0.01 of it, prefer the most interpretable one.
INTERPRETABILITY = ['Logistic Regression', 'Decision Tree', 'KNN', 'SVM (RBF)', 'Random Forest', 'Hist Gradient Boosting', 'Soft Voting']
cands = {}
for track in ['A', 'B']:
    c = {n: tuned[track][n].best_score_ for n in SEARCH}
    c['Soft Voting'] = [r['cv_macro_f1'] for r in ens_rows if r['track'] == track][0]
    cands[track] = c

FINAL = {}
for track in ['A', 'B']:
    best = max(cands[track].values())
    near = [n for n, v in cands[track].items() if v >= best - 0.01]
    chosen = sorted(near, key=INTERPRETABILITY.index)[0]
    FINAL[track] = chosen
    print(f"Track {track}: best CV macro-F1 = {best:.3f} | within 0.01: {near}")
    print(f"          chosen (most interpretable among near-ties): {chosen} (CV macro-F1 = {cands[track][chosen]:.3f})\n")

def get_estimator(track, name):
    return ensembles[track] if name == 'Soft Voting' else tuned[track][name].best_estimator_
final_models = {t: get_estimator(t, FINAL[t]) for t in FINAL}

# %%
# One-time evaluation on the held-out test set. All tuned models are reported for transparency; the final choice above
# was made on training CV only.
def evaluate(model, Xte, yte_, classes=CLASSES):
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    auc = roc_auc_score(yte_, proba, multi_class='ovr', average='macro', labels=list(model.classes_))
    return {'accuracy': accuracy_score(yte_, pred), 'balanced_acc': balanced_accuracy_score(yte_, pred),
            'macro_f1': f1_score(yte_, pred, average='macro'), 'recall_high': recall_high(yte_, pred),
            'precision_high': precision_score(yte_, pred, labels=['High Risk'], average=None, zero_division=0)[0],
            'roc_auc_ovr': auc}

test_rows = []
for track in ['A', 'B']:
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    base = DummyClassifier(strategy='most_frequent').fit(Xtr, y3_train)
    test_rows.append({'track': track, 'model': 'Majority baseline', 'final': False, **evaluate(base, Xte, y3_test)})
    for name in SEARCH:
        test_rows.append({'track': track, 'model': name, 'final': FINAL[track] == name,
                          **evaluate(tuned[track][name].best_estimator_, Xte, y3_test)})
    test_rows.append({'track': track, 'model': 'Soft Voting', 'final': FINAL[track] == 'Soft Voting',
                      **evaluate(ensembles[track], Xte, y3_test)})
test_df = pd.DataFrame(test_rows)

for track in ['A', 'B']:
    print(f"=== Track {track}: test-set results (n = {len(y3_test)}) ===")
    print(test_df[test_df['track'] == track].drop(columns='track').round(3).to_string(index=False))
    print()

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for r, track in enumerate(['A', 'B']):
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    pred = final_models[track].predict(Xte)
    cm = confusion_matrix(y3_test, pred, labels=CLASSES)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[r, 0], cbar=False)
    axes[r, 0].set_title(f'Track {track}: {FINAL[track]} (counts)')
    sns.heatmap(cmn, annot=True, fmt='.2f', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[r, 1], cbar=False, vmin=0, vmax=1)
    axes[r, 1].set_title(f'Track {track}: row-normalised (recall per class)')
    for ax in axes[r]:
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
plt.tight_layout()
plt.show()

for track in ['A', 'B']:
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    print(f"\n=== Track {track}: {FINAL[track]} - per-class report on the test set ===")
    print(classification_report(y3_test, final_models[track].predict(Xte), labels=CLASSES, digits=3, zero_division=0))

# %%
# With only 130 test students, every metric is noisy. A bootstrap over the test set shows how much.
rng = np.random.default_rng(SEED)
def bootstrap_ci(y_true, y_pred, n=2000):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1s, rec = [], []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        f1s.append(f1_score(y_true[i], y_pred[i], average='macro'))
        rec.append(recall_high(y_true[i], y_pred[i]))
    return np.percentile(f1s, [2.5, 97.5]), np.percentile(rec, [2.5, 97.5])

for track in ['A', 'B']:
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    pred = final_models[track].predict(Xte)
    f1_ci, rec_ci = bootstrap_ci(y3_test, pred)
    print(f"Track {track} ({FINAL[track]}): macro-F1 = {f1_score(y3_test, pred, average='macro'):.3f} "
          f"(95% CI {f1_ci[0]:.2f}-{f1_ci[1]:.2f}) | High Risk recall = {recall_high(y3_test, pred):.3f} "
          f"(95% CI {rec_ci[0]:.2f}-{rec_ci[1]:.2f})")

# %%
# Binary task: at_risk_fail (G3 < 10). This is the model behind a simple "likely to fail" probability in the dashboard.
BIN_SEARCH = {
    'Logistic Regression': (LogisticRegression(max_iter=5000, class_weight='balanced'),
                            {'C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, 'grid'),
    'Random Forest': (RandomForestClassifier(class_weight='balanced', random_state=SEED, n_jobs=1),
                      {'n_estimators': [200, 400], 'max_depth': [None, 4, 6], 'min_samples_leaf': [1, 3, 5, 10],
                       'max_features': ['sqrt', 0.3]}, 'random'),
    'Hist Gradient Boosting': (HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED),
                               {'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [2, 3], 'max_iter': [80, 150],
                                'min_samples_leaf': [10, 20, 40], 'l2_regularization': [0, 1.0]}, 'random'),
}

bin_models, bin_rows = {'A': {}, 'B': {}}, []
for track in ['A', 'B']:
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    for name, (est, grid, kind) in BIN_SEARCH.items():
        if kind == 'grid':
            s = GridSearchCV(est, grid, scoring='average_precision', cv=CV_TUNE, n_jobs=-1)
        else:
            s = RandomizedSearchCV(est, grid, n_iter=12, scoring='average_precision', cv=CV_TUNE, n_jobs=-1, random_state=SEED)
        s.fit(Xtr, yb_train)
        bin_models[track][name] = s.best_estimator_
        bin_rows.append({'track': track, 'model': name, 'cv_pr_auc': s.best_score_})
bin_cv = pd.DataFrame(bin_rows)
base_rate = yb_train.mean()
print(f"Positive rate (a random classifier's PR-AUC would be about {base_rate:.3f})")
print(bin_cv.round(3).to_string(index=False))

# %%
# Decision threshold: chosen on out-of-fold training predictions by maximising F2 (recall counts twice as much as precision,
# because missing a failing student is worse than a false alarm). The test set is not used for this choice.
BIN_FINAL, BIN_THRESH, bin_rows = {}, {}, []
for track in ['A', 'B']:
    Xtr, Xte = FEATURE_SETS[FS_CHOICE[track]]
    best_name = bin_cv[bin_cv['track'] == track].sort_values('cv_pr_auc', ascending=False)['model'].iloc[0]
    model = bin_models[track][best_name]
    oof = cross_val_predict(clone(model), Xtr, yb_train, cv=CV_TUNE, method='predict_proba')[:, 1]
    grid_t = np.linspace(0.05, 0.95, 91)
    f2 = [fbeta_score(yb_train, (oof >= t).astype(int), beta=2) for t in grid_t]
    thr = float(grid_t[int(np.argmax(f2))])
    BIN_FINAL[track], BIN_THRESH[track] = best_name, thr

    proba = model.predict_proba(Xte)[:, 1]
    for label, t in [('threshold 0.50', 0.5), (f'threshold {thr:.2f} (F2-tuned)', thr)]:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yb_test, pred).ravel()
        bin_rows.append({'track': track, 'model': best_name, 'setting': label,
                         'precision': precision_score(yb_test, pred, zero_division=0), 'recall': recall_score(yb_test, pred),
                         'f1': f1_score(yb_test, pred), 'false_alarm_rate': fp / (fp + tn), 'TP': tp, 'FN': fn, 'FP': fp,
                         'PR_AUC': average_precision_score(yb_test, proba), 'ROC_AUC': roc_auc_score(yb_test, proba)})
bin_test = pd.DataFrame(bin_rows)
print(bin_test.round(3).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, track in zip(axes, ['A', 'B']):
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    proba = bin_models[track][BIN_FINAL[track]].predict_proba(Xte)[:, 1]
    p, r, _ = precision_recall_curve(yb_test, proba)
    ax.plot(r, p, lw=2, label=f'{BIN_FINAL[track]} (PR-AUC {average_precision_score(yb_test, proba):.2f})')
    ax.axhline(yb_test.mean(), color='gray', linestyle='--', label=f'No-skill ({yb_test.mean():.2f})')
    ax.set_title(f'Track {track}: precision-recall curve for G3 < 10 (test set)')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_ylim(0, 1.02)
    ax.legend(loc='lower left')
plt.tight_layout()
plt.show()

# %%
# Rebuild the raw test rows (same seed and stratification as Part 2) so that errors can be read in original units.
raw = pd.read_csv('student-por.csv', sep=';')
raw['Risk_Category'] = raw['G3'].apply(lambda g: 'High Risk' if g < 10 else ('Medium Risk' if g <= 13 else 'Low Risk'))
_, test_raw = train_test_split(raw, test_size=0.20, stratify=raw['Risk_Category'], random_state=SEED)
test_raw = test_raw.reset_index(drop=True)
assert (test_raw['G3'].values == yte['G3'].values).all() and (test_raw['Risk_Category'].values == y3_test.values).all()
print("Raw test rows aligned with the processed test matrices:", len(test_raw))

ORDER = {c: i for i, c in enumerate(CLASSES)}
def error_kind(t, p):
    d = abs(ORDER[t] - ORDER[p])
    return 'correct' if d == 0 else ('one level off' if d == 1 else 'two levels off (High <-> Low)')

err_rows = []
for track in ['A', 'B']:
    pred = pd.Series(final_models[track].predict(FEATURE_SETS[FS_CHOICE[track]][1]))
    kinds = pd.Series([error_kind(t, p) for t, p in zip(y3_test, pred)]).value_counts()
    for k in ['correct', 'one level off', 'two levels off (High <-> Low)']:
        err_rows.append({'track': track, 'error type': k, 'students': int(kinds.get(k, 0)), 'share %': 100 * kinds.get(k, 0) / len(pred)})
print(pd.DataFrame(err_rows).round(1).to_string(index=False))

# %%
# Where do the mistakes happen? Compare the true G3 of wrong predictions with the class thresholds (9|10 and 13|14).
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, track in zip(axes, ['A', 'B']):
    pred = pd.Series(final_models[track].predict(FEATURE_SETS[FS_CHOICE[track]][1]))
    wrong = (pred.values != y3_test.values)
    g3 = test_raw['G3']
    bins = np.arange(-0.5, 20.6, 1)
    ax.hist(g3[~wrong], bins=bins, alpha=0.7, label='Correct', color='#55a868', edgecolor='white')
    ax.hist(g3[wrong], bins=bins, alpha=0.8, label='Wrong', color='#c44e52', edgecolor='white')
    ax.axvline(9.5, color='k', linestyle='--', lw=1)
    ax.axvline(13.5, color='k', linestyle='--', lw=1)
    ax.set_title(f'Track {track}: true G3 of correct vs wrong predictions')
    ax.set_xlabel('Final grade G3')
    ax.set_ylabel('Students (test set)')
    ax.legend()
plt.tight_layout()
plt.show()

for track in ['A', 'B']:
    pred = pd.Series(final_models[track].predict(FEATURE_SETS[FS_CHOICE[track]][1]))
    wrong = pred.values != y3_test.values
    near = test_raw['G3'].isin([8, 9, 10, 11, 12, 13, 14, 15])
    print(f"Track {track}: {wrong.sum()} wrong predictions; "
          f"{int((wrong & near.values).sum())} of them ({100 * (wrong & near.values).sum() / max(wrong.sum(), 1):.0f}%) "
          f"have a true G3 within 1-2 points of a class threshold (8-15)")

# %%
# The 5 test students with G3 = 0 (likely dropouts / non-completers) are the clearest High Risk cases.
zero_idx = test_raw.index[test_raw['G3'] == 0]
tab = pd.DataFrame({'G1': test_raw.loc[zero_idx, 'G1'], 'G2': test_raw.loc[zero_idx, 'G2'], 'failures': test_raw.loc[zero_idx, 'failures'],
                    'absences': test_raw.loc[zero_idx, 'absences']})
for track in ['A', 'B']:
    pred = final_models[track].predict(FEATURE_SETS[FS_CHOICE[track]][1])
    tab[f'pred_{track}'] = pred[zero_idx]
print("Students with G3 = 0 in the test set and what each track predicted:")
print(tab.to_string())

# %%
# The students that the final Track B model gets wrong, in original units (G1, G2, G3, failures, absences, studytime)
predB = pd.Series(final_models['B'].predict(FEATURE_SETS[FS_CHOICE['B']][1]), name='pred_B')
predA = pd.Series(final_models['A'].predict(FEATURE_SETS[FS_CHOICE['A']][1]), name='pred_A')
view = pd.concat([test_raw[['G1', 'G2', 'G3', 'failures', 'absences', 'studytime', 'higher', 'Risk_Category']], predA, predB], axis=1)
view['B_error'] = [error_kind(t, p) for t, p in zip(view['Risk_Category'], view['pred_B'])]
print("Track B mistakes (test set):")
print(view[view['B_error'] != 'correct'].drop(columns='B_error').to_string())

# %%
# Permutation importance on the test set (drop in macro-F1 when one feature is shuffled; 30 repeats)
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
imp_tables = {}
for ax, track in zip(axes, ['A', 'B']):
    Xte = FEATURE_SETS[FS_CHOICE[track]][1]
    pi = permutation_importance(final_models[track], Xte, y3_test, scoring='f1_macro', n_repeats=30, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({'feature': Xte.columns, 'mean': pi.importances_mean, 'std': pi.importances_std}).sort_values('mean', ascending=False)
    imp_tables[track] = imp
    top = imp.head(12).iloc[::-1]
    ax.barh(top['feature'], top['mean'], xerr=top['std'], color='#4c72b0' if track == 'A' else '#dd8452')
    ax.set_title(f'Track {track}: {FINAL[track]} - permutation importance (top 12)')
    ax.set_xlabel('Drop in macro-F1 when shuffled')
plt.tight_layout()
plt.show()
for track in ['A', 'B']:
    print(f"Track {track} top 8:", [(r.feature, round(r['mean'], 3)) for _, r in imp_tables[track].head(8).iterrows()])

# %%
# Direction of the effects, from a plain logistic regression on Track A (tuned C, balanced classes): High Risk vs the others
lrA = tuned['A']['Logistic Regression'].best_estimator_
XtrA = FEATURE_SETS[FS_CHOICE['A']][0]
coef = pd.Series(lrA.coef_[list(lrA.classes_).index('High Risk')], index=XtrA.columns).sort_values()
show = pd.concat([coef.head(8), coef.tail(8)])
plt.figure(figsize=(8, 6))
plt.barh(show.index, show.values, color=['#55a868' if v < 0 else '#c44e52' for v in show.values])
plt.axvline(0, color='k', lw=0.8)
plt.title('Track A logistic regression: coefficients for High Risk\n(red = raises High Risk odds, green = lowers them)')
plt.xlabel('Coefficient (features are standardised)')
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, track in zip(axes, ['A', 'B']):
    Xtr = FEATURE_SETS[FS_CHOICE[track]][0]
    sizes, tr_s, va_s = learning_curve(clone(final_models[track]), Xtr, y3_train, cv=CV_TUNE, scoring='f1_macro',
                                       train_sizes=np.linspace(0.2, 1.0, 6), n_jobs=-1, random_state=SEED)
    ax.plot(sizes, tr_s.mean(axis=1), marker='o', label='Training')
    ax.plot(sizes, va_s.mean(axis=1), marker='s', label='Cross-validation')
    ax.fill_between(sizes, va_s.mean(axis=1) - va_s.std(axis=1), va_s.mean(axis=1) + va_s.std(axis=1), alpha=0.15)
    ax.set_title(f'Track {track}: learning curve ({FINAL[track]})')
    ax.set_xlabel('Training examples')
    ax.set_ylabel('macro-F1')
    ax.set_ylim(0, 1.05)
    ax.legend()
plt.tight_layout()
plt.show()

# %%
os.makedirs('models', exist_ok=True)

artifacts = {}
for track in ['A', 'B']:
    bundle3 = {'model': final_models[track], 'model_name': FINAL[track], 'features': list(FEATURE_SETS[FS_CHOICE[track]][0].columns),
               'classes': list(final_models[track].classes_), 'task': '3-class risk category'}
    joblib.dump(bundle3, f'models/risk_3class_track{track}.joblib')
    bundleb = {'model': bin_models[track][BIN_FINAL[track]], 'model_name': BIN_FINAL[track], 'threshold': BIN_THRESH[track],
               'features': list(FEATURE_SETS[FS_CHOICE[track]][0].columns), 'task': 'binary fail (G3 < 10)'}
    joblib.dump(bundleb, f'models/fail_binary_track{track}.joblib')

summary = {'feature_set_used': FS_CHOICE, 'final_3class': FINAL, 'final_binary': BIN_FINAL, 'binary_threshold': BIN_THRESH,
           'test_3class': {t: test_df[(test_df['track'] == t) & (test_df['final'])].iloc[0].drop(['track', 'final']).to_dict() for t in ['A', 'B']},
           'tuned_params': {t: {n: tuned[t][n].best_params_ for n in SEARCH} for t in ['A', 'B']}}
with open('models/model_summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)

exp1.to_csv('models/exp1_model_comparison_cv.csv', index=False)
exp_imb.to_csv('models/exp2_imbalance_cv.csv', index=False)
tune_df.to_csv('models/exp3_tuning_results.csv', index=False)
test_df.to_csv('models/final_test_results_3class.csv', index=False)
bin_test.to_csv('models/final_test_results_binary.csv', index=False)

# Reload check: the saved Track A bundle must reproduce the same predictions
chk = joblib.load('models/risk_3class_trackA.joblib')
same = (chk['model'].predict(XA_test[chk['features']]) == final_models['A'].predict(FEATURE_SETS[FS_CHOICE['A']][1])).all()
print("Saved files:", sorted(os.listdir('models')))
print("Reload check (Track A predictions identical):", bool(same))

# %%
final = test_df[test_df['final']].copy()
final['task'] = '3-class risk'
print("FINAL MODELS - held-out test set (n = 130)")
print(final[['track', 'model', 'accuracy', 'balanced_acc', 'macro_f1', 'recall_high', 'precision_high', 'roc_auc_ovr']].round(3).to_string(index=False))
print()
print(bin_test[bin_test['setting'].str.contains('F2')][['track', 'model', 'precision', 'recall', 'f1', 'false_alarm_rate', 'PR_AUC', 'ROC_AUC']].round(3).to_string(index=False))