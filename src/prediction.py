"""Cold-start checks and inference helpers for previously completed matches."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.feature_engineering import MODEL_FEATURES, HISTORY_FEATURES, PLAYER_FEATURES, PLAYER_FORM_METRICS
from src.recommendations import generate_recommendations, summarize_prediction_signal

MIN_HISTORY = 5
MODELS_ROOT=Path(__file__).resolve().parents[1]/"models"

def model_directory(game="BGMI"):
    slug="".join(ch.lower() if ch.isalnum() else "_" for ch in game).strip("_")
    return MODELS_ROOT/slug

class InsufficientHistoryError(ValueError): pass

def load_artifact(name,game="BGMI"):
    path=model_directory(game)/f"{name}_model.pkl"
    if not path.exists(): return None
    try: return joblib.load(path)
    except Exception: return None

def next_match_features(bundle, tournament_id, team_id, map_name="Unknown", stage="Unknown", before_match_number=None):
    from src.feature_engineering import build_training_frame
    frame=build_training_frame(bundle)
    hist=frame[frame["team_id"].astype(str)==str(team_id)].sort_values([c for c in ["date","match_number","tournament_id","match_id"] if c in frame])
    event_matches=bundle["matches"][bundle["matches"]["tournament_id"].astype(str)==str(tournament_id)].copy()
    if event_matches.empty and len(hist)<MIN_HISTORY:
        raise InsufficientHistoryError(f"Insufficient historical data: this team has {len(hist)} match records; at least {MIN_HISTORY} are required.")
    if event_matches.empty: raise ValueError("The selected tournament has no match records.")
    event_matches["match_number"] = pd.to_numeric(event_matches["match_number"], errors="coerce")
    if before_match_number is None:
        target=event_matches.sort_values("match_number").iloc[-1]
        cutoff=int(target["match_number"])+1
    else:
        cutoff=int(before_match_number)
        candidates=event_matches[event_matches["match_number"]==cutoff]
        if candidates.empty and cutoff == int(event_matches["match_number"].max()) + 1:
            target=event_matches.sort_values("match_number").iloc[-1]
        elif candidates.empty:
            raise ValueError("Choose a valid match number from the selected tournament.")
        else:
            target=candidates.iloc[0]
    target_date=pd.to_datetime(target["date"],errors="coerce",utc=True)
    hist_dates=pd.to_datetime(hist["date"],errors="coerce",utc=True)
    earlier=hist_dates < target_date
    same_event=(hist["tournament_id"].astype(str)==str(tournament_id))
    same_day=(hist_dates==target_date)
    earlier_same_event=same_event & same_day & (pd.to_numeric(hist.get("match_number"),errors="coerce")<cutoff)
    hist=hist[earlier | earlier_same_event].copy()
    if len(hist)<MIN_HISTORY:
        raise InsufficientHistoryError(f"Insufficient historical data: this team has {len(hist)} match records in this tournament; at least {MIN_HISTORY} are required.")
    row={"team_id":str(team_id),"tournament_id":str(tournament_id),"stage":stage or "Unknown","map":map_name or "Unknown","prior_matches":len(hist)}
    for col in ["placement","kills","damage","survival_time","total_points","win","top_5","engagement_count"]:
        series=pd.to_numeric(hist[col],errors="coerce")
        row[f"prior_{col}_all"]=float(series.mean()) if series.notna().any() else np.nan
        row[f"prior_{col}_last5"]=float(series.tail(5).mean()) if series.tail(5).notna().any() else np.nan
    drops=hist.get("drop_location",pd.Series(dtype=object)).dropna().astype(str).str.strip()
    drops=drops[drops!=""]
    row["previous_drop_location"]=drops.mode().iloc[0] if not drops.empty else "Unknown"
    # Player form uses completed matches only and a roster observed in this event.
    p=bundle.get("player_match_stats",pd.DataFrame()).copy(); matches=bundle.get("matches",pd.DataFrame()).copy()
    pform={f"player_form_{c}":np.nan for c in PLAYER_FORM_METRICS}; pform.update({"player_form_score":np.nan,"player_form_roster_count":0})
    if not p.empty and {"player_id","match_id","team_id"}.issubset(p.columns):
        match_order=[c for c in ["match_id","tournament_id","date","match_number"] if c in matches]
        p=p.merge(matches[match_order],on="match_id",how="inner")
        # Never use a roster or performance row from at/after the forecast cutoff.
        p=p[p["match_id"].astype(str).isin(set(hist["match_id"].astype(str)))].copy(); p["date"]=pd.to_datetime(p["date"],errors="coerce",utc=True)
        team_rows=p[p["team_id"].astype(str)==str(team_id)]
        if not team_rows.empty:
            team_rows=team_rows.sort_values([c for c in ["date","match_number","match_id"] if c in team_rows])
            latest_row=team_rows.iloc[-1]; latest=latest_row["date"]; latest_match=str(latest_row["match_id"])
            roster=team_rows[team_rows["match_id"].astype(str)==latest_match]
            player_ids=roster["player_id"].dropna().astype(str).unique().tolist()
            if "match_number" in p and pd.notna(latest_row.get("match_number")):
                p=p[(p["date"]<latest)|((p["date"]==latest)&(pd.to_numeric(p["match_number"],errors="coerce")<=float(latest_row["match_number"]))) ]
            else: p=p[p["date"]<=latest]
            per_player=p.groupby("player_id")[[c for c in PLAYER_FORM_METRICS if c in p]].mean(numeric_only=True)
            player_ids=[pid for pid in player_ids if pid in per_player.index.astype(str)]
            pform["player_form_roster_count"]=len(player_ids)
            for col in PLAYER_FORM_METRICS:
                if col in per_player:
                    vals=pd.to_numeric(per_player.reindex(player_ids)[col],errors="coerce").dropna()
                    if not vals.empty: pform[f"player_form_{col}"]=float(vals.mean())
            if not per_player.empty and player_ids:
                weights={"kills":.35,"damage":.35,"assists":.15,"survival_time":.15}; scores=[]
                for pid in player_ids:
                    parts=[(per_player[col].rank(pct=True).get(pid),weight) for col,weight in weights.items() if col in per_player and pd.notna(per_player[col].get(pid))]
                    denominator=sum(w for _,w in parts)
                    if denominator: scores.append(100*sum(float(v)*w for v,w in parts)/denominator)
                if scores: pform["player_form_score"]=float(np.mean(scores))
    row.update(pform)
    return pd.DataFrame([{c:row.get(c,np.nan) for c in MODEL_FEATURES}]), hist

def _class_probability(artifact, X):
    model=artifact["model"]
    result=str(model.predict(X)[0]); confidence=None; probabilities={}
    if hasattr(model,"predict_proba"):
        values=model.predict_proba(X)[0]
        probabilities={str(label):float(p) for label,p in zip(model.classes_,values)}
        confidence=max(probabilities.values()) if probabilities else None
    return result,confidence,probabilities

def predict_team(bundle, tournament_id, team_id, stage="Unknown", map_name="Unknown",game="BGMI",before_match_number=None):
    X,hist=next_match_features(bundle,tournament_id,team_id,map_name,stage,before_match_number)
    def mean_or_none(column):
        if column not in hist: return None
        values=pd.to_numeric(hist[column],errors="coerce").dropna()
        return float(values.mean()) if len(values) else None
    recent=hist.tail(5)
    placements=pd.to_numeric(hist.get("placement",pd.Series(dtype=float)),errors="coerce").dropna()
    trend="stable"
    if len(placements)>=4:
        split=max(1,len(placements)//2); earlier=float(placements.iloc[:split].mean()); later=float(placements.iloc[split:].mean())
        trend="improving" if later < earlier else "declining" if later > earlier else "stable"
    win_values=pd.to_numeric(hist.get("win",pd.Series(dtype=float)),errors="coerce").dropna()
    result={
        "historical_matches": len(hist),
        "historical_stats": {
            "avg_placement": mean_or_none("placement"),
            "avg_kills": mean_or_none("kills"),
            "avg_damage": mean_or_none("damage"),
            "avg_survival_time": mean_or_none("survival_time"),
            "avg_points": mean_or_none("total_points"),
            "wins": int(win_values.sum()) if len(win_values) else None,
            "recent_placements": pd.to_numeric(recent.get("placement",pd.Series(dtype=float)),errors="coerce").dropna().tolist(),
            "recent_kills": pd.to_numeric(recent.get("kills",pd.Series(dtype=float)),errors="coerce").dropna().tolist(),
            "recent_points": pd.to_numeric(recent.get("total_points",pd.Series(dtype=float)),errors="coerce").dropna().tolist(),
            "placement_trend": trend,
        },
        "predictions": {},
        "feature_importance": [],
        "team_context": {"map_name": map_name, "stage": stage, "tournament_id": tournament_id, "team_id": team_id},
    }
    for name,display in [("strategy","strategy"),("drop","drop")]:
        artifact=load_artifact(name,game)
        if artifact:
            label,conf,probs=_class_probability(artifact,X)
            ordered=sorted(probs.items(),key=lambda x:x[1],reverse=True)
            result["predictions"][display]={"label":label,"confidence":conf,"probabilities":ordered[:3]}
    strategy_artifact=load_artifact("strategy",game)
    if strategy_artifact:
        from src.feature_engineering import strategy_labels
        distribution=strategy_labels(hist,strategy_artifact["strategy_thresholds"]).value_counts(normalize=True).mul(100)
        result["historical_strategy_distribution"]={str(k):float(v) for k,v in distribution.items()}
    win=load_artifact("win",game)
    if win:
        model=win["model"]; classes=list(model.classes_); proba=model.predict_proba(X)[0]
        result["predictions"]["win"]={"probability":float(proba[classes.index(1)]),"calibrated":bool(win.get("calibrated")),"method":win.get("calibration_method")}
    placement=load_artifact("placement",game)
    if placement:
        model=placement["model"]; value=float(model.predict(X)[0]); loq,hiq=placement["residual_quantiles"]
        participant_counts=bundle["team_match_stats"].groupby("match_id")["team_id"].nunique()
        max_teams=int(participant_counts.max()) if not participant_counts.empty else None
        lo=max(1,value+loq); hi=max(lo,value+hiq)
        if max_teams: lo=min(lo,max_teams); hi=min(max(lo,hi),max_teams)
        result["predictions"]["placement"]={"estimate":value,"range":[lo,hi],"range_method":placement.get("range_method")}
    result["feature_importance"]=_load_global_importance(game)
    result.update(summarize_prediction_signal(result))
    result["recommendations"]=generate_recommendations(result)
    result["any_model_available"]=bool(result["predictions"])
    return result

def _load_global_importance(game="BGMI"):
    import json
    path=model_directory(game)/"metrics.json"
    if not path.exists(): return []
    try: return json.loads(path.read_text(encoding="utf-8")).get("strategy",{}).get("feature_importance",[])[:8]
    except (OSError,ValueError): return []
