"""Strategy behavior labels and time-aware supervised strategy prediction."""
from src.feature_engineering import MODEL_FEATURES, fit_strategy_thresholds, strategy_labels
from src.model_utils import chronological_split, compare_classifiers, normalized_permutation_importance, save_model

def train_strategy(frame):
    rows = frame[frame["prior_matches"] >= 3].dropna(subset=["date", "kills"]).copy()
    if not rows["placement"].notna().any() and ("placement_points" not in rows or not rows["placement_points"].notna().any()):
        raise ValueError("Strategy training needs verified kills and either finish placement or placement points.")
    if len(rows) < 40: raise ValueError("Strategy training needs at least 40 labeled team-matches with three prior matches.")
    train, test, cutoff = chronological_split(rows)
    thresholds = fit_strategy_thresholds(train)
    y_train = strategy_labels(train, thresholds)
    y_test = strategy_labels(test, thresholds)
    if y_train.nunique() < 2: raise ValueError("Historical behavior only forms one strategy class; add more verified team-match data.")
    def fold_labels(tr_indices,va_indices):
        fold_train=train.iloc[tr_indices]; fold_valid=train.iloc[va_indices]
        fold_thresholds=fit_strategy_thresholds(fold_train)
        return strategy_labels(fold_train,fold_thresholds),strategy_labels(fold_valid,fold_thresholds)
    time_groups = train[["date", "match_number"]] if "match_number" in train else train["date"]
    selected, model, comparison = compare_classifiers(train[MODEL_FEATURES], y_train, test[MODEL_FEATURES], y_test, MODEL_FEATURES,time_groups,cv_labeler=fold_labels)
    importance = normalized_permutation_importance(model, test[MODEL_FEATURES], y_test, MODEL_FEATURES)
    artifact = {"model": model, "features": MODEL_FEATURES, "strategy_thresholds": thresholds, "strategy_label_method": "Training-only outcome quartiles: high kills/engagements -> Aggressive; top-quartile placement with below-median kills -> Placement-focused; remaining observations -> Balanced."}
    path = save_model("strategy", artifact)
    return {"selected_model": selected, "comparisons": comparison, "cutoff_date": cutoff, "train_rows": len(train), "test_rows": len(test), "class_distribution_train": {str(k):int(v) for k,v in y_train.value_counts().items()}, "class_distribution_test": {str(k):int(v) for k,v in y_test.value_counts().items()}, "label_method": artifact["strategy_label_method"], "feature_importance": importance, "model_file": str(path.relative_to(path.parents[1]))}
