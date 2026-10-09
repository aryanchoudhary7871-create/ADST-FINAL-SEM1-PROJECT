"""Project training entry point: python train.py --game BGMI"""
import argparse
from src.train import train_all
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parent
games=yaml.safe_load((ROOT/"config"/"games.yaml").read_text(encoding="utf-8"))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Train time-aware models for one configured game")
    parser.add_argument("--game",choices=list(games),default="BGMI")
    args=parser.parse_args()
    try:
        if not games[args.game].get("enabled"):
            raise ValueError(f"{args.game} is disabled until a verified dataset/adapter is configured.")
        result = train_all(args.game)
        if result.get("status") == "unavailable": print(result.get("message", "Training unavailable."))
        else:
            slug="".join(ch.lower() if ch.isalnum() else "_" for ch in args.game).strip("_")
            print(f"Training complete. See models/{slug}/metrics.json for chronological evaluation.")
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Training stopped: {exc}")
