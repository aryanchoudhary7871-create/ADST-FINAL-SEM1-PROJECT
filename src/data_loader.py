"""Load normalized tables and report missing data without inventing rows."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SCHEMAS = {
    "tournaments": ["tournament_id", "game", "tournament_name", "season", "year", "region", "stage"],
    "teams": ["team_id", "team_name", "game", "region"],
    "players": ["player_id", "player_name", "team_id", "game", "role", "active_from", "active_to"],
    "matches": ["match_id", "tournament_id", "stage", "match_number", "map", "date"],
    "team_match_stats": ["match_id", "team_id", "placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "top_5", "win", "drop_location", "rotation_data", "zone_position", "engagement_count"],
    "player_match_stats": ["match_id", "player_id", "team_id", "kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots", "role"],
}

def _read(name: str, path: Path = RAW) -> pd.DataFrame:
    file = path / f"{name}.csv"
    if not file.exists():
        return pd.DataFrame(columns=SCHEMAS[name])
    return pd.read_csv(file, dtype={"tournament_id":"string", "team_id":"string", "player_id":"string", "match_id":"string"})

def load_bundle(path: Path | None = None) -> dict[str, pd.DataFrame]:
    # The web application and model trainer read SQLite by default. Passing a
    # directory remains supported for validation/import workflows and tests.
    if path is None:
        from src.database import load_bundle as load_sqlite_bundle
        return load_sqlite_bundle()
    return {name: _read(name, path) for name in SCHEMAS}

def populated(bundle: dict[str, pd.DataFrame], table: str) -> bool:
    return table in bundle and not bundle[table].empty

def scope_bundle(bundle: dict[str, pd.DataFrame], game: str) -> dict[str,pd.DataFrame]:
    """Keep one game's records together so its models never train on another game."""
    out={name:frame.copy() for name,frame in bundle.items()}
    tournaments=out["tournaments"]
    if tournaments.empty or "game" not in tournaments:
        out["tournaments"]=tournaments.iloc[0:0]
        return out
    tournaments=tournaments[tournaments["game"].astype(str).str.casefold()==game.casefold()].copy()
    out["tournaments"]=tournaments
    tournament_ids=set(tournaments["tournament_id"].dropna().astype(str)) if "tournament_id" in tournaments else set()
    matches=out["matches"]
    if not matches.empty and "tournament_id" in matches: matches=matches[matches["tournament_id"].astype(str).isin(tournament_ids)].copy()
    else: matches=matches.iloc[0:0]
    out["matches"]=matches
    match_ids=set(matches["match_id"].dropna().astype(str)) if "match_id" in matches else set()
    teams=out["teams"]
    if not teams.empty and "game" in teams: teams=teams[teams["game"].astype(str).str.casefold()==game.casefold()].copy()
    else: teams=teams.iloc[0:0]
    out["teams"]=teams
    team_ids=set(teams["team_id"].dropna().astype(str)) if "team_id" in teams else set()
    for name in ["team_match_stats","player_match_stats"]:
        table=out[name]
        if not table.empty and "match_id" in table: table=table[table["match_id"].astype(str).isin(match_ids)].copy()
        else: table=table.iloc[0:0]
        if not table.empty and "team_id" in table: table=table[table["team_id"].astype(str).isin(team_ids)].copy()
        out[name]=table
    players=out["players"]
    if not players.empty and "team_id" in players: players=players[players["team_id"].astype(str).isin(team_ids)].copy()
    else: players=players.iloc[0:0]
    out["players"]=players
    return out
