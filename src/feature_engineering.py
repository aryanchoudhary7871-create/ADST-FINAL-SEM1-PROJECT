"""Leakage-safe, time-ordered team and historical player feature creation."""
import numpy as np
import pandas as pd

OUTCOME_COLUMNS = ["placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "top_5", "win", "engagement_count"]
TEAM_HISTORY_COLUMNS = ["placement", "placement_points", "kills", "assists", "total_points", "survival_time", "damage", "knockdowns", "first_eliminations", "top_5", "win", "engagement_count"]
PLAYER_FORM_COLUMNS = ["kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots"]
BASE_FEATURES = ["team_id", "tournament_id", "stage", "map", "previous_drop_location", "prior_matches"]
HISTORY_FEATURES = [f"prior_{c}_{window}" for c in ["placement", "kills", "damage", "survival_time", "total_points", "win", "top_5", "engagement_count"] for window in ["all", "last5"]]
PLAYER_FORM_METRICS = ["kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots"]
PLAYER_FEATURES = [f"player_form_{c}" for c in PLAYER_FORM_METRICS] + ["player_form_score", "player_form_roster_count"]
MODEL_FEATURES = BASE_FEATURES + HISTORY_FEATURES + PLAYER_FEATURES

def _prior_player_form(bundle: dict[str, pd.DataFrame], matches: pd.DataFrame) -> pd.DataFrame:
    players = bundle.get("player_match_stats", pd.DataFrame()).copy()
    if players.empty or not {"player_id", "match_id", "team_id"}.issubset(players.columns):
        return pd.DataFrame(columns=["match_id", "team_id", *PLAYER_FEATURES])
    match_order=[c for c in ["match_id","date","match_number"] if c in matches]
    p = players.merge(matches[match_order], on="match_id", how="inner", validate="m:1")
    p["date"] = pd.to_datetime(p["date"], errors="coerce", utc=True)
    order=[c for c in ["date","match_number","match_id","player_id"] if c in p]
    p = p.dropna(subset=["date"]).sort_values(order)
    keys = ["player_id"]
    for col in PLAYER_FORM_COLUMNS:
        if col not in p: p[col] = np.nan
        p[col] = pd.to_numeric(p[col], errors="coerce")
        p[f"prior_player_{col}"] = p.groupby(keys, sort=False)[col].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    rename = {f"prior_player_{c}": f"player_form_{c}" for c in PLAYER_FORM_COLUMNS}
    p = p.rename(columns=rename)
    # Percentile-rank prior player form within each match-date cohort, then
    # combine only observed components into a descriptive 0-100 composite.
    score_parts = {"player_form_kills": .35, "player_form_damage": .35, "player_form_assists": .15, "player_form_survival_time": .15}
    weighted, weights = 0.0, 0.0
    for metric, weight in score_parts.items():
        rank_col = f"rank_{metric}"
        p[rank_col] = p.groupby("date", sort=False)[metric].rank(pct=True)
        weighted = weighted + p[rank_col].fillna(0) * weight
        weights = weights + p[rank_col].notna() * weight
    p["player_form_score"] = (weighted / weights.replace(0, np.nan)) * 100
    agg={f"player_form_{c}": (f"player_form_{c}", "mean") for c in PLAYER_FORM_COLUMNS}
    agg.update({"player_form_score":("player_form_score","mean"),"player_form_roster_count":("player_id","nunique")})
    return p.groupby(["match_id", "team_id"], as_index=False).agg(**agg)

def build_training_frame(bundle: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create one example per team-match using only earlier matches as X."""
    stats = bundle.get("team_match_stats", pd.DataFrame()).copy()
    matches = bundle.get("matches", pd.DataFrame()).copy()
    teams = bundle.get("teams", pd.DataFrame()).copy()
    tournaments = bundle.get("tournaments", pd.DataFrame()).copy()
    if stats.empty or matches.empty or teams.empty or tournaments.empty:
        columns=list(dict.fromkeys([*MODEL_FEATURES, *OUTCOME_COLUMNS, "match_id", "tournament_id", "team_id", "date", "team_name", "tournament_name", "drop_location"]))
        return pd.DataFrame(columns=columns)
    match_cols = [c for c in ["match_id", "tournament_id", "stage", "match_number", "map", "date"] if c in matches]
    frame = stats.merge(matches[match_cols], on="match_id", how="inner", validate="m:1")
    tourn_cols = [c for c in ["tournament_id", "game", "tournament_name", "year", "region"] if c in tournaments]
    frame = frame.merge(tournaments[tourn_cols], on="tournament_id", how="inner", validate="m:1")
    team_cols = [c for c in ["team_id", "team_name"] if c in teams]
    frame = frame.merge(teams[team_cols], on="team_id", how="inner", validate="m:1")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["date", "tournament_id", "team_id"]).sort_values(["date", "match_number" if "match_number" in frame else "match_id", "tournament_id", "team_id"]).reset_index(drop=True)
    for col in OUTCOME_COLUMNS:
        if col not in frame: frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in ["team_id", "tournament_id", "stage", "map"]:
        if col not in frame: frame[col] = "Unknown"
    frame["stage"] = frame["stage"].fillna("Unknown").astype(str)
    frame["map"] = frame["map"].fillna("Unknown").astype(str)
    form = _prior_player_form(bundle, matches)
    if not form.empty:
        frame = frame.merge(form, on=["match_id", "team_id"], how="left", validate="1:1")
    for c in PLAYER_FEATURES:
        if c not in frame: frame[c] = np.nan
    # Stable source team IDs carry form across tournaments. IDs are deliberately
    # only merged across events when the source gives the exact same team label.
    group_keys = ["team_id"]
    for name, group in frame.groupby(group_keys, sort=False, dropna=False):
        idx = group.index
        frame.loc[idx, "prior_matches"] = np.arange(len(group), dtype=float)
        for col in ["placement", "kills", "damage", "survival_time", "total_points", "win", "top_5", "engagement_count"]:
            series = group[col]
            frame.loc[idx, f"prior_{col}_all"] = series.shift(1).expanding(min_periods=1).mean().to_numpy()
            frame.loc[idx, f"prior_{col}_last5"] = series.shift(1).rolling(5, min_periods=1).mean().to_numpy()
    # A drop tendency is only computed from the team's earlier observed drops.
    frame["previous_drop_location"] = "Unknown"
    if "drop_location" in frame:
        for _, group in frame.groupby(group_keys, sort=False, dropna=False):
            seen: dict[str, int] = {}
            for ix, value in zip(group.index, group["drop_location"].fillna("")):
                frame.at[ix, "previous_drop_location"] = max(seen, key=seen.get) if seen else "Unknown"
                text = str(value).strip()
                if text: seen[text] = seen.get(text, 0) + 1
    frame["prior_matches"] = pd.to_numeric(frame["prior_matches"], errors="coerce").fillna(0)
    return frame

def fit_strategy_thresholds(training_rows: pd.DataFrame) -> dict[str, float]:
    """Training-only thresholds for transparent behavior-based labels."""
    def q(col, value, fallback):
        s = pd.to_numeric(training_rows.get(col, pd.Series(dtype=float)), errors="coerce").dropna()
        return float(s.quantile(value)) if not s.empty else fallback
    return {"kills_high": q("kills", .75, 0), "kills_median": q("kills", .5, 0), "placement_good": q("placement", .25, 1), "placement_poor": q("placement", .60, 1), "engagement_high": q("engagement_count", .75, 0), "placement_points_high": q("placement_points", .75, 0)}

def strategy_labels(outcomes: pd.DataFrame, thresholds: dict[str, float]) -> pd.Series:
    """Map observed in-match behavior to explainable classes; never use as X."""
    kills = pd.to_numeric(outcomes.get("kills"), errors="coerce")
    placement = pd.to_numeric(outcomes.get("placement", pd.Series(np.nan, index=outcomes.index)), errors="coerce")
    engagement = pd.to_numeric(outcomes.get("engagement_count"), errors="coerce").fillna(0)
    labels = np.full(len(outcomes), "Balanced", dtype=object)
    aggressive = ((kills >= thresholds["kills_high"]) & (kills > 0)) | ((engagement >= thresholds["engagement_high"]) & (engagement > 0))
    if placement.notna().any():
        placement_first = (placement <= thresholds["placement_good"]) & (kills <= thresholds["kills_median"])
    else:
        placement_points = pd.to_numeric(outcomes.get("placement_points", pd.Series(np.nan, index=outcomes.index)), errors="coerce")
        placement_first = (placement_points >= thresholds.get("placement_points_high", float("inf"))) & (kills <= thresholds["kills_median"])
    labels[aggressive.to_numpy()] = "Aggressive"
    labels[placement_first.to_numpy()] = "Placement-focused"
    return pd.Series(labels, index=outcomes.index, name="strategy_label")
