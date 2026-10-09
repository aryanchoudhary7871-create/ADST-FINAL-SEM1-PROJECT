"""Time-aware placement regression with a validation-residual range."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.base import clone
from src.feature_engineering import MODEL_FEATURES
from src.model_utils import chronological_split, chronological_cv_indices, make_pipeline, save_model

def train_placement(frame):
    rows=frame[frame["prior_matches"]>=3].dropna(subset=["date","placement"]).copy()
    if len(rows)<40: raise ValueError("Placement regression needs at least 40 labeled team-matches with three prior matches.")
    train,test,cutoff=chronological_split(rows)
    candidates={"Random Forest Regressor":RandomForestRegressor(n_estimators=220,min_samples_leaf=2,n_jobs=-1,random_state=42),"Gradient Boosting Regressor":GradientBoostingRegressor(n_estimators=140,learning_rate=.04,max_depth=2,loss="huber",random_state=42)}
    time_groups = train[["date", "match_number"]] if "match_number" in train else train["date"]
    splitter=chronological_cv_indices(time_groups); comparison={}; fitted={}
    for name,estimator in candidates.items():
        scores=[]
        for tr,va in splitter:
            pipe=make_pipeline(clone(estimator),MODEL_FEATURES); pipe.fit(train.iloc[tr][MODEL_FEATURES],train.iloc[tr]["placement"])
            scores.append(mean_absolute_error(train.iloc[va]["placement"],pipe.predict(train.iloc[va][MODEL_FEATURES])))
        model=make_pipeline(estimator,MODEL_FEATURES); model.fit(train[MODEL_FEATURES],train["placement"]); pred=model.predict(test[MODEL_FEATURES])
        comparison[name]={"cv_mae_mean":float(np.mean(scores)),"test_mae":float(mean_absolute_error(test["placement"],pred)),"test_rmse":float(np.sqrt(mean_squared_error(test["placement"],pred))),"cv_folds":len(scores)}; fitted[name]=model
    selected=min(comparison,key=lambda name:comparison[name]["cv_mae_mean"])
    model=fitted[selected]; residual=test["placement"].to_numpy()-model.predict(test[MODEL_FEATURES])
    q10,q90=np.quantile(residual,[.10,.90])
    path=save_model("placement",{"model":model,"features":MODEL_FEATURES,"residual_quantiles":[float(q10),float(q90)],"range_method":"10th–90th percentile of chronological holdout residuals"})
    return {"selected_model":selected,"comparisons":comparison,"cutoff_date":cutoff,"train_rows":len(train),"test_rows":len(test),"residual_quantiles":[float(q10),float(q90)],"range_method":"10th–90th percentile of chronological holdout residuals","model_file":str(path.relative_to(path.parents[1]))}
