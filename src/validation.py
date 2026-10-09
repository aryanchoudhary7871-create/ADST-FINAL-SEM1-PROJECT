"""Schema, key, value, and relationship checks for normalized match data."""
from dataclasses import dataclass, asdict
import pandas as pd
from src.data_loader import SCHEMAS

@dataclass
class ValidationReport:
    table: str
    rows: int
    missing_cells: int
    duplicate_rows: int
    invalid_rows: int
    missing_columns: list[str]
    optional_columns_missing: list[str]
    errors: list[str]
    @property
    def valid(self): return not self.errors and not self.missing_columns
    def to_dict(self): return asdict(self) | {"valid": self.valid}

REQUIRED = {
    "tournaments": ["tournament_id", "game", "tournament_name", "year"],
    "teams": ["team_id", "team_name", "game"],
    "players": ["player_id", "player_name", "team_id", "game"],
    "matches": ["match_id", "tournament_id", "date"],
    "team_match_stats": ["match_id", "team_id"],
    "player_match_stats": ["match_id", "player_id", "team_id"],
}
NUMERIC_NONNEGATIVE = {
    "tournaments": ["year"],
    "matches": ["match_number"],
    "team_match_stats": ["placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "engagement_count"],
    "player_match_stats": ["kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots"],
}
UNIQUE_KEYS = {"tournaments":["tournament_id"],"teams":["team_id"],"players":["player_id"],"matches":["match_id"]}

def validate_table(name: str, frame: pd.DataFrame) -> ValidationReport:
    errors, required_missing = [], sorted(set(REQUIRED[name]) - set(frame.columns))
    optional_missing = sorted(set(SCHEMAS[name]) - set(REQUIRED[name]) - set(frame.columns))
    if required_missing: errors.append("Required schema columns are missing.")
    missing_cells = int(frame.isna().sum().sum()) if not frame.empty else 0
    duplicates = int(frame.duplicated().sum()) if not frame.empty else 0
    invalid = 0
    for col in NUMERIC_NONNEGATIVE.get(name, []):
        if col in frame:
            values = pd.to_numeric(frame[col], errors="coerce")
            invalid += int((frame[col].notna() & values.isna()).sum())
            invalid += int((values.notna() & (values < 0)).sum())
    key=UNIQUE_KEYS.get(name,[])
    if key and set(key).issubset(frame.columns): invalid += int(frame.duplicated(key).sum())
    if name == "team_match_stats" and {"match_id", "team_id"}.issubset(frame.columns):
        invalid += int(frame.duplicated(["match_id", "team_id"]).sum())
    if name == "player_match_stats" and {"match_id", "player_id"}.issubset(frame.columns):
        invalid += int(frame.duplicated(["match_id", "player_id"]).sum())
    for col in REQUIRED.get(name, []):
        if col in frame and not frame.empty and frame[col].isna().any():
            errors.append(f"Required values are missing in {col}.")
    if duplicates: errors.append(f"{duplicates} duplicate rows found.")
    if invalid: errors.append(f"{invalid} invalid numeric/duplicate-key rows found.")
    if name == "matches" and "date" in frame and not frame.empty:
        parsed = pd.to_datetime(frame["date"], errors="coerce", utc=True)
        if parsed.isna().any(): errors.append("One or more match dates are not valid ISO-compatible dates.")
    if name == "team_match_stats" and "win" in frame and frame["win"].notna().any():
        wins = pd.to_numeric(frame["win"], errors="coerce").dropna()
        if not wins.isin([0,1]).all(): errors.append("win must be encoded as 0 or 1.")
    if name == "team_match_stats" and "top_5" in frame and frame["top_5"].notna().any():
        flags=pd.to_numeric(frame["top_5"],errors="coerce").dropna()
        if not flags.isin([0,1]).all(): errors.append("top_5 must be encoded as 0 or 1.")
    return ValidationReport(name, len(frame), missing_cells, duplicates, invalid, required_missing, optional_missing, errors)

def validate_bundle(bundle: dict[str, pd.DataFrame]) -> list[ValidationReport]:
    reports = [validate_table(name, bundle.get(name, pd.DataFrame())) for name in SCHEMAS]
    tables = bundle
    if not tables.get("matches", pd.DataFrame()).empty and not tables.get("tournaments", pd.DataFrame()).empty and {"tournament_id"}.issubset(tables["tournaments"].columns) and {"tournament_id"}.issubset(tables["matches"].columns):
        ids = set(tables["tournaments"]["tournament_id"].dropna().astype(str))
        unknown = set(tables["matches"]["tournament_id"].dropna().astype(str)) - ids
        if unknown: reports.append(ValidationReport("relationships", 0, 0, 0, len(unknown), [], [], ["Matches reference unknown tournament_id values."]))
    if not tables.get("team_match_stats", pd.DataFrame()).empty and not tables.get("teams", pd.DataFrame()).empty and {"team_id"}.issubset(tables["teams"].columns) and {"team_id"}.issubset(tables["team_match_stats"].columns):
        ids = set(tables["teams"]["team_id"].dropna().astype(str))
        unknown = set(tables["team_match_stats"]["team_id"].dropna().astype(str)) - ids
        if unknown: reports.append(ValidationReport("relationships", 0, 0, 0, len(unknown), [], [], ["Team statistics reference unknown team_id values."]))
    if not tables.get("team_match_stats", pd.DataFrame()).empty and not tables.get("matches", pd.DataFrame()).empty and {"match_id"}.issubset(tables["matches"].columns) and {"match_id"}.issubset(tables["team_match_stats"].columns):
        ids = set(tables["matches"]["match_id"].dropna().astype(str))
        unknown = set(tables["team_match_stats"]["match_id"].dropna().astype(str)) - ids
        if unknown: reports.append(ValidationReport("relationships", 0, 0, 0, len(unknown), [], [], ["Team statistics reference unknown match_id values."]))
    if not tables.get("player_match_stats", pd.DataFrame()).empty and not tables.get("players", pd.DataFrame()).empty and {"player_id"}.issubset(tables["players"].columns) and {"player_id"}.issubset(tables["player_match_stats"].columns):
        ids=set(tables["players"]["player_id"].dropna().astype(str))
        unknown=set(tables["player_match_stats"]["player_id"].dropna().astype(str))-ids
        if unknown: reports.append(ValidationReport("relationships",0,0,0,len(unknown),[],[],["Player statistics reference unknown player_id values."]))
        if {"team_id"}.issubset(tables["players"].columns) and {"team_id"}.issubset(tables["player_match_stats"].columns):
            registered=tables["players"].dropna(subset=["player_id","team_id"])
            player_teams=dict(zip(registered["player_id"].astype(str),registered["team_id"].astype(str)))
            mismatch=tables["player_match_stats"].dropna(subset=["player_id","team_id"])
            mismatch=mismatch[mismatch.apply(lambda row: str(row["player_id"]) in player_teams and str(row["team_id"]) != player_teams[str(row["player_id"])],axis=1)]
            if not mismatch.empty: reports.append(ValidationReport("relationships",0,0,0,len(mismatch),[],[],["Player match statistics reference a team different from the player's registered team."]))
    if not tables.get("player_match_stats", pd.DataFrame()).empty and not tables.get("matches", pd.DataFrame()).empty and {"match_id"}.issubset(tables["matches"].columns) and {"match_id"}.issubset(tables["player_match_stats"].columns):
        ids=set(tables["matches"]["match_id"].dropna().astype(str))
        unknown=set(tables["player_match_stats"]["match_id"].dropna().astype(str))-ids
        if unknown: reports.append(ValidationReport("relationships",0,0,0,len(unknown),[],[],["Player statistics reference unknown match_id values."]))
    return reports
