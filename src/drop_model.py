"""Predict a categorical historical drop tendency when source labels exist."""
from src.feature_engineering import MODEL_FEATURES
from src.model_utils import chronological_split, compare_classifiers, normalized_permutation_importance, save_model

def train_drop(frame):
    rows = frame[frame["prior_matches"] >= 3].dropna(subset=["date", "drop_location"]).copy()
    rows["drop_location"] = rows["drop_location"].astype(str).str.strip()
    rows = rows[rows["drop_location"] != ""]
    if len(rows) < 40 or rows["drop_location"].nunique() < 2: raise ValueError("Drop prediction needs at least 40 verified labeled team-matches across two locations.")
    train, test, cutoff = chronological_split(rows)
    selected, model, comparison = compare_classifiers(train[MODEL_FEATURES], train["drop_location"], test[MODEL_FEATURES], test["drop_location"], MODEL_FEATURES,train["date"])
    importance = normalized_permutation_importance(model,test[MODEL_FEATURES],test["drop_location"],MODEL_FEATURES)
    path=save_model("drop",{"model":model,"features":MODEL_FEATURES,"locations":sorted(rows["drop_location"].unique().tolist()),"coordinates_available":False})
    return {"selected_model":selected,"comparisons":comparison,"cutoff_date":cutoff,"train_rows":len(train),"test_rows":len(test),"location_count":int(rows["drop_location"].nunique()),"feature_importance":importance,"model_file":str(path.relative_to(path.parents[1]))}
