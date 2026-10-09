"""Calibrated team win probability and standard probability metrics."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from src.feature_engineering import MODEL_FEATURES
from src.model_utils import chronological_split, chronological_cv_indices, make_pipeline, save_model

def train_win(frame):
    rows=frame[frame["prior_matches"]>=3].dropna(subset=["date","win"]).copy(); rows["win"]=rows["win"].astype(int)
    if len(rows)<50 or rows["win"].nunique()!=2: raise ValueError("Win-probability training needs at least 50 labeled team-matches and verified examples of wins and non-wins.")
    train,test,cutoff=chronological_split(rows)
    if train["win"].nunique()!=2: raise ValueError("The training period must include both wins and non-wins.")
    time_groups = train[["date", "match_number"]] if "match_number" in train else train["date"]
    cv_folds=chronological_cv_indices(time_groups)
    estimator=make_pipeline(RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced_subsample",n_jobs=-1,random_state=42),MODEL_FEATURES)
    calibrated=CalibratedClassifierCV(estimator=estimator,method="sigmoid",cv=cv_folds)
    calibrated.fit(train[MODEL_FEATURES],train["win"])
    classes=list(calibrated.classes_); positive=classes.index(1)
    probability=calibrated.predict_proba(test[MODEL_FEATURES])[:,positive]; pred=(probability>=.5).astype(int)
    auc=float(roc_auc_score(test["win"],probability)) if test["win"].nunique()==2 else None
    frac_pos,mean_pred=calibration_curve(test["win"],probability,n_bins=min(8,max(2,len(test)//10)),strategy="quantile")
    path=save_model("win",{"model":calibrated,"features":MODEL_FEATURES,"positive_class":1,"calibrated":True,"calibration_method":"sigmoid; time-series folds"})
    return {"model":"Calibrated Random Forest","cutoff_date":cutoff,"train_rows":len(train),"test_rows":len(test),"accuracy":float(accuracy_score(test["win"],pred)),"roc_auc":auc,"log_loss":float(log_loss(test["win"],probability,labels=[0,1])) if len(set(test["win"]))>1 else None,"brier_score":float(brier_score_loss(test["win"],probability)),"calibration_curve":{"observed_rate":frac_pos.tolist(),"mean_predicted_probability":mean_pred.tolist()},"model_file":str(path.relative_to(path.parents[1]))}
