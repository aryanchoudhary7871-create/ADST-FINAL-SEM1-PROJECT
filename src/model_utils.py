"""Shared preprocessing, chronological split, CV and model persistence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CATEGORICAL = ["team_id", "tournament_id", "stage", "map", "previous_drop_location"]

def make_pipeline(model, feature_columns):
    cats = [c for c in feature_columns if c in CATEGORICAL]
    nums = [c for c in feature_columns if c not in cats]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=3, max_categories=40, sparse_output=False))])
    prep = ColumnTransformer([("numeric", numeric, nums), ("categorical", categorical, cats)], sparse_threshold=0)
    return Pipeline([("preprocessor", prep), ("estimator", model)])

def chronological_split(frame, date_column="date", test_fraction=.20):
    data = frame.sort_values(date_column).reset_index(drop=True)
    dates = pd.Series(data[date_column].dropna().unique()).sort_values().tolist()
    if len(dates) < 2: raise ValueError("At least two distinct match dates are needed for time-aware evaluation.")
    split_at = min(max(int(len(dates) * (1-test_fraction)), 1), len(dates)-1)
    cutoff = dates[split_at]
    train = data[data[date_column] < cutoff].copy()
    test = data[data[date_column] >= cutoff].copy()
    if train.empty or test.empty: raise ValueError("Could not form a chronological train/test split.")
    return train, test, str(cutoff)

def _cv_splits(n_rows):
    return min(4, max(2, n_rows // 25))

def chronological_cv_indices(dates, max_splits=4):
    """Return folds split on unique dates so rows from one date stay together."""
    if isinstance(dates, pd.DataFrame):
        date_values = pd.to_datetime(dates["date"], errors="coerce", utc=True).reset_index(drop=True)
        if "match_number" in dates:
            order = pd.to_numeric(dates["match_number"], errors="coerce").reset_index(drop=True)
            group_keys = pd.Series(list(zip(date_values, order)))
        else:
            group_keys = date_values
        unique = group_keys.dropna().drop_duplicates().tolist()
        unique.sort()
        n_splits = min(max_splits, max(2, len(unique)//2))
        if len(unique) <= n_splits: raise ValueError("Not enough distinct chronological groups for time-series cross-validation.")
        folds=[]
        for train_group_idx, valid_group_idx in TimeSeriesSplit(n_splits=n_splits).split(unique):
            train_groups={unique[i] for i in train_group_idx}; valid_groups={unique[i] for i in valid_group_idx}
            train_idx=np.flatnonzero(group_keys.isin(train_groups).to_numpy()); valid_idx=np.flatnonzero(group_keys.isin(valid_groups).to_numpy())
            if len(train_idx) and len(valid_idx): folds.append((train_idx,valid_idx))
        if len(folds)<2: raise ValueError("Not enough time-ordered folds to validate the model.")
        return folds
    values=pd.to_datetime(pd.Series(dates).reset_index(drop=True),errors="coerce",utc=True)
    unique=values.dropna().drop_duplicates().sort_values().reset_index(drop=True)
    n_splits=min(max_splits,max(2,len(unique)//2))
    if len(unique)<=n_splits: raise ValueError("Not enough distinct dates for time-series cross-validation.")
    folds=[]
    for train_date_idx,test_date_idx in TimeSeriesSplit(n_splits=n_splits).split(unique):
        train_dates=set(unique.iloc[train_date_idx]); test_dates=set(unique.iloc[test_date_idx])
        train_idx=np.flatnonzero(values.isin(train_dates).to_numpy()); test_idx=np.flatnonzero(values.isin(test_dates).to_numpy())
        if len(train_idx) and len(test_idx): folds.append((train_idx,test_idx))
    if len(folds)<2: raise ValueError("Not enough time-ordered folds to validate the model.")
    return folds

def compare_classifiers(X_train, y_train, X_test, y_test, feature_columns, dates, seed=42, cv_labeler=None):
    if y_train.nunique() < 2: raise ValueError("Training period contains fewer than two target classes.")
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=220, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=.05, max_depth=2, random_state=seed),
    }
    folds = chronological_cv_indices(dates)
    results, cv_scores, fitted = {}, {}, {}
    for name, estimator in candidates.items():
        fold_scores = []
        for tr, va in folds:
            y_fit,y_valid=(y_train.iloc[tr],y_train.iloc[va]) if cv_labeler is None else cv_labeler(tr,va)
            if y_fit.nunique() < 2: continue
            pipe = make_pipeline(estimator.__class__(**estimator.get_params()), feature_columns)
            pipe.fit(X_train.iloc[tr], y_fit)
            fold_scores.append(f1_score(y_valid, pipe.predict(X_train.iloc[va]), average="weighted", zero_division=0))
        cv_scores[name] = float(np.mean(fold_scores)) if fold_scores else None
        final_pipe = make_pipeline(estimator, feature_columns)
        final_pipe.fit(X_train, y_train)
        pred = final_pipe.predict(X_test)
        labels=sorted(pd.Series(y_train).astype(str).unique().tolist())
        results[name] = {"validation_cv_f1_weighted": cv_scores[name], "test_accuracy": float(accuracy_score(y_test,pred)), "test_precision_weighted": float(precision_score(y_test,pred,average="weighted",zero_division=0)), "test_recall_weighted": float(recall_score(y_test,pred,average="weighted",zero_division=0)), "test_f1_weighted": float(f1_score(y_test,pred,average="weighted",zero_division=0)), "confusion_matrix": confusion_matrix(y_test,pred,labels=labels).tolist(), "class_labels": labels, "classification_report": classification_report(y_test,pred,labels=labels,output_dict=True,zero_division=0), "cv_folds": len(fold_scores)}
        fitted[name] = final_pipe
    viable = {k:v for k,v in cv_scores.items() if v is not None and np.isfinite(v)}
    if not viable: raise ValueError("Not enough time-ordered history for cross-validation.")
    selected = max(viable, key=viable.get)
    return selected, fitted[selected], results

def normalized_permutation_importance(model, X, y, feature_columns, scoring="f1_weighted"):
    from sklearn.inspection import permutation_importance
    result = permutation_importance(model, X, y, n_repeats=5, random_state=42, scoring=scoring, n_jobs=-1)
    vals = np.maximum(result.importances_mean, 0)
    total = vals.sum()
    if total: vals = vals / total
    return [{"feature": name, "importance": float(v), "method": "normalized holdout permutation importance"} for name, v in sorted(zip(feature_columns, vals), key=lambda x:x[1], reverse=True)]

def save_model(name, payload):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}_model.pkl"
    joblib.dump(payload, path, compress=3)
    return path

def save_metrics(metrics):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
