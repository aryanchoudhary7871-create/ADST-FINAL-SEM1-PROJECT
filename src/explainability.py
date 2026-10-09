"""Model explanation helpers; no hand-authored feature contribution shares."""
from src.model_utils import normalized_permutation_importance

def holdout_feature_importance(model, X_holdout, y_holdout, features, metric="f1_weighted"):
    return normalized_permutation_importance(model,X_holdout,y_holdout,features,scoring=metric)
