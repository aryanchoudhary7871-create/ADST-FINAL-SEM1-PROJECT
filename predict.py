"""Command-line inference: python predict.py --tournament ID --team ID"""
import argparse, json
from pathlib import Path
import yaml
from src.data_loader import load_bundle
from src.prediction import predict_team, InsufficientHistoryError

def main():
    parser=argparse.ArgumentParser(description="Predict from verified historical team-match records")
    config=yaml.safe_load((Path(__file__).resolve().parent/"config"/"games.yaml").read_text(encoding="utf-8"))
    parser.add_argument("--game",choices=list(config),default="BGMI")
    parser.add_argument("--tournament",required=True,help="tournament_id stored in the SQLite database")
    parser.add_argument("--team",required=True,help="team_id stored in the SQLite database")
    parser.add_argument("--stage",default="Unknown")
    parser.add_argument("--map",dest="map_name",default="Unknown")
    args=parser.parse_args()
    try:
        result=predict_team(load_bundle(),args.tournament,args.team,args.stage,args.map_name,args.game)
    except (InsufficientHistoryError,ValueError) as exc:
        raise SystemExit(str(exc))
    if not result["any_model_available"]:
        raise SystemExit("Models are unavailable. Add verified data and run python train.py; no prediction was generated.")
    print(json.dumps(result,indent=2,default=str))

if __name__=="__main__": main()
