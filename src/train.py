"""Train all available outcomes using strict chronological evaluation."""
from pathlib import Path
import pandas as pd
from src.data_loader import load_bundle, scope_bundle
from src.validation import validate_bundle
from src.source_registry import source_metadata_issues
from src.feature_engineering import build_training_frame
import src.model_utils as model_utils
from src.strategy_model import train_strategy
from src.drop_model import train_drop
from src.win_model import train_win
from src.placement_model import train_placement
import yaml

ROOT=Path(__file__).resolve().parents[1]

def _slug(game): return "".join(ch.lower() if ch.isalnum() else "_" for ch in game).strip("_")

def train_all(game="BGMI"):
    game_config=yaml.safe_load((ROOT/"config"/"games.yaml").read_text(encoding="utf-8"))[game]
    if not game_config.get("enabled",False): return {"status":"unavailable","game":game,"message":f"{game} is disabled until a verified dataset/adapter is configured.","outcomes":{}}
    slug=_slug(game); model_dir=ROOT/"models"/slug
    model_dir.mkdir(parents=True,exist_ok=True)
    model_utils.MODELS_DIR=model_dir; model_utils.METRICS_PATH=model_dir/"metrics.json"
    bundle=scope_bundle(load_bundle(),game)
    reports=validate_bundle(bundle)
    errors=[f"{r.table}: {e}" for r in reports for e in r.errors]
    errors.extend(source_metadata_issues(bundle))
    if errors: raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
    if bundle["team_match_stats"].empty:
        return {"status":"unavailable","game":game,"message":f"No verified {game} team-match statistics are loaded. Add source-attributed records under data/raw/ and run validate_data.py before training.","outcomes":{}}
    frame=build_training_frame(bundle)
    if frame.empty: raise ValueError("No joinable team-match records. Check match_id, team_id, tournament_id and date relationships.")
    frame.to_csv(Path(__file__).resolve().parents[1]/"data"/"processed"/"supervised_features.csv",index=False)
    metrics={"status":"trained","game":game,"dataset_rows":len(frame),"tournament_count":int(frame["tournament_id"].nunique()),"team_count":int(frame["team_id"].nunique()),"player_count":int(bundle["players"]["player_id"].nunique()) if not bundle["players"].empty else int(bundle["player_match_stats"]["player_id"].nunique()) if not bundle["player_match_stats"].empty else 0,"match_count":int(frame["match_id"].nunique()),"date_min":str(frame["date"].min()),"date_max":str(frame["date"].max()),"validation":"chronological holdout and date-grouped TimeSeriesSplit; current match outcomes excluded from predictor features","features":__import__("src.feature_engineering",fromlist=["MODEL_FEATURES"]).MODEL_FEATURES,"outcomes":{},"unavailable_outcomes":{}}
    trainers={"strategy":train_strategy,"drop":train_drop,"win":train_win,"placement":train_placement}
    enabled_outcomes={"strategy":game_config.get("strategy_prediction",True),"drop":game_config.get("drop_prediction",False),"win":game_config.get("win_prediction",True),"placement":game_config.get("placement_prediction",True)}
    for name,trainer in trainers.items():
        if not enabled_outcomes[name]:
            metrics["unavailable_outcomes"][name]=f"{name.title()} prediction is not defined for {game}."
            continue
        try:
            metrics["outcomes"][name]=trainer(frame)
            print(f"{name}: trained")
        except ValueError as exc:
            metrics["unavailable_outcomes"][name]=str(exc)
            print(f"{name}: unavailable — {exc}")
    metrics["status"]="trained" if metrics["outcomes"] else "unavailable"
    model_utils.save_metrics(metrics)
    return metrics

if __name__=="__main__":
    try:
        result=train_all()
        if result["status"]=="unavailable": print(result["message"])
        else: print(f"Saved evaluation in {(model_utils.MODELS_DIR/'metrics.json')}")
    except (OSError,ValueError,KeyError) as exc:
        raise SystemExit(f"Training stopped: {exc}")
