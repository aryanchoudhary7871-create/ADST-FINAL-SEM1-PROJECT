"""SQLite persistence for normalized tournament and match records."""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "esports.db"

SCHEMAS = {
    "tournaments": ["tournament_id", "game", "tournament_name", "season", "year", "region", "stage"],
    "teams": ["team_id", "team_name", "game", "region"],
    "players": ["player_id", "player_name", "team_id", "game", "role", "active_from", "active_to"],
    "matches": ["match_id", "tournament_id", "stage", "match_number", "map", "date"],
    "team_match_stats": ["match_id", "team_id", "placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "top_5", "win", "drop_location", "rotation_data", "zone_position", "engagement_count"],
    "player_match_stats": ["match_id", "player_id", "team_id", "kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots", "role"],
}

NUMERIC = {"year", "match_number", "placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "top_5", "win", "engagement_count", "knocks", "deaths", "headshots"}

def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con

def init_db(path=DB_PATH):
    statements = [
        "CREATE TABLE IF NOT EXISTS tournaments (tournament_id TEXT PRIMARY KEY, game TEXT NOT NULL, tournament_name TEXT NOT NULL, season TEXT, year INTEGER NOT NULL, region TEXT, stage TEXT)",
        "CREATE TABLE IF NOT EXISTS teams (team_id TEXT PRIMARY KEY, team_name TEXT NOT NULL, game TEXT NOT NULL, region TEXT)",
        "CREATE TABLE IF NOT EXISTS players (player_id TEXT PRIMARY KEY, player_name TEXT NOT NULL, team_id TEXT, game TEXT NOT NULL, role TEXT, active_from TEXT, active_to TEXT, FOREIGN KEY(team_id) REFERENCES teams(team_id))",
        "CREATE TABLE IF NOT EXISTS matches (match_id TEXT PRIMARY KEY, tournament_id TEXT NOT NULL, stage TEXT, match_number INTEGER, map TEXT, date TEXT NOT NULL, FOREIGN KEY(tournament_id) REFERENCES tournaments(tournament_id))",
        "CREATE TABLE IF NOT EXISTS team_match_stats (match_id TEXT NOT NULL, team_id TEXT NOT NULL, placement REAL, placement_points REAL, kills REAL, assists REAL, total_points REAL, survival_time REAL, damage REAL, knockdowns REAL, first_eliminations REAL, top_5 INTEGER, win INTEGER, drop_location TEXT, rotation_data TEXT, zone_position TEXT, engagement_count REAL, PRIMARY KEY(match_id,team_id), FOREIGN KEY(match_id) REFERENCES matches(match_id), FOREIGN KEY(team_id) REFERENCES teams(team_id))",
        "CREATE TABLE IF NOT EXISTS player_match_stats (match_id TEXT NOT NULL, player_id TEXT NOT NULL, team_id TEXT NOT NULL, kills REAL, assists REAL, damage REAL, survival_time REAL, knocks REAL, deaths REAL, headshots REAL, role TEXT, PRIMARY KEY(match_id,player_id), FOREIGN KEY(match_id) REFERENCES matches(match_id), FOREIGN KEY(player_id) REFERENCES players(player_id), FOREIGN KEY(team_id) REFERENCES teams(team_id))",
        "CREATE TABLE IF NOT EXISTS prediction_history (id INTEGER PRIMARY KEY AUTOINCREMENT, game TEXT NOT NULL, tournament_id TEXT, team_id TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, payload_json TEXT NOT NULL)",
    ]
    with connect(path) as con:
        for sql in statements: con.execute(sql)
        con.execute("CREATE INDEX IF NOT EXISTS idx_matches_tournament_date ON matches(tournament_id,date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_team_stats_team ON team_match_stats(team_id)")

def load_bundle(path=DB_PATH):
    init_db(path)
    with connect(path) as con:
        return {name: pd.read_sql_query(f"SELECT * FROM {name}", con) for name in SCHEMAS}

def row_counts(path=DB_PATH):
    init_db(path)
    with connect(path) as con:
        return {name: con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in SCHEMAS}

def import_csv_directory(directory, path=DB_PATH):
    """Load normalized CSV tables after validation; empty templates are ignored."""
    from src.validation import validate_bundle, REQUIRED
    from src.data_service import read_csv_resilient
    directory = Path(directory)
    bundle = {}
    for name, columns in SCHEMAS.items():
        file = directory / f"{name}.csv"
        bundle[name] = read_csv_resilient(file)[0] if file.exists() else pd.DataFrame(columns=columns)
        if bundle[name].empty and len(bundle[name].columns) == 0: bundle[name] = pd.DataFrame(columns=columns)
        missing = set(REQUIRED[name]) - set(bundle[name].columns)
        if missing: raise ValueError(f"{file.name} is missing columns: {', '.join(sorted(missing))}")
        # Missing optional fields remain NULL in SQLite, rather than making a
        # valid partial source schema fail import.
        bundle[name] = bundle[name].reindex(columns=columns)
    reports = validate_bundle(bundle)
    errors = [f"{r.table}: {'; '.join(r.errors)}" for r in reports if r.errors]
    if errors: raise ValueError("CSV import rejected: " + " | ".join(errors))
    required_data = ["tournaments", "teams", "matches", "team_match_stats"]
    empty_core = [name for name in required_data if bundle[name].empty]
    if empty_core:
        raise ValueError("No import performed; required normalized event tables contain no records: " + ", ".join(empty_core) + ". The existing SQLite database was left unchanged.")
    from src.source_registry import source_metadata_issues
    provenance_errors = source_metadata_issues(bundle, data_dir=directory.parent)
    if provenance_errors: raise ValueError("CSV import requires complete verified source metadata first: " + " | ".join(provenance_errors))
    init_db(path)
    order = ["tournaments", "teams", "players", "matches", "team_match_stats", "player_match_stats"]
    with connect(path) as con:
        con.execute("PRAGMA defer_foreign_keys=ON")
        con.execute("DELETE FROM prediction_history")
        for name in reversed(order): con.execute(f"DELETE FROM {name}")
        for name in order:
            frame = bundle[name]
            if frame.empty: continue
            for col in frame.columns:
                if col in NUMERIC:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame = frame.astype(object).where(pd.notna(frame), None)
            frame.to_sql(name, con, if_exists="append", index=False)
    return row_counts(path)
