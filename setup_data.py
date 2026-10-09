"""Retrieve and normalize BGMI 2026 Grand Finals scorecards into SQLite."""
from __future__ import annotations

from datetime import date
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
import json
import re
import sys
import urllib.error
import urllib.request

import pandas as pd
from lxml import html

ROOT = Path(__file__).resolve().parent
EVENTS = [
    {"slug":"bgis-2026", "path":"grand-final", "id":"BGIS_2026_GRAND_FINALS", "name":"BGIS 2026 Grand Finals", "final_start":"2026-03-27", "home":"https://www.16score.com/bgmi-series/bgis-2026/points-table"},
    {"slug":"bmps-2026", "path":"grand-finals", "id":"BMPS_2026_GRAND_FINALS", "name":"BMPS 2026 Grand Finals", "final_start":"2026-06-19", "home":"https://www.16score.com/bgmi-series/bmps-2026/points-table"},
    {"slug":"bgms-2026", "path":"grand-finals", "id":"BGMS_S5_2026_GRAND_FINALS", "name":"BGMI Masters Series Season 5 2026 Grand Finals", "final_start":"2026-09-04", "home":"https://www.16score.com/bgmi-series/bgms-2026/points-table"},
]
SOURCE_ID = "16SCORE_BGMI_2026_GRAND_FINALS"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "BGMI-Esports-Research/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_match(markup: str, event: dict[str, str], match_number: int) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Parse one published match scorecard and require all source fields."""
    doc = html.fromstring(markup)
    headings = [" ".join(node.xpath(".//text()")) for node in doc.xpath("//h1")]
    heading = next((text for text in headings if "Match" in text), "")
    map_match = re.search(r"\b(Erangel|Miramar|Rondo)\b", heading, flags=re.I)
    if not map_match or f"Match {match_number}" not in heading:
        raise ValueError(f"Match {match_number}: could not verify match heading/map from source.")
    date_matches = re.findall(r'\\?"startDate\\?"\s*:\s*\\?"(2026-\d{2}-\d{2})T', markup)
    event_days = [value for value in date_matches if value >= event["final_start"]]
    if not event_days:
        raise ValueError(f"Match {match_number}: source did not provide its exact 2026 match date.")
    # Match-specific startDate is repeated by the page's metadata; it is the
    # latest of the event dates on that match page, unlike the season start.
    match_date = max(event_days)

    tables = pd.read_html(StringIO(markup), flavor="lxml")
    score_table = next((table for table in tables if {"#", "TN", "FP", "PP", "TP"}.issubset(set(map(str, table.columns)))), None)
    if score_table is None:
        raise ValueError(f"Match {match_number}: the scorecard columns (#, TN, FP, PP, TP) were not found.")
    dom_tables = doc.xpath("//table")
    rows = []
    for table in dom_tables:
        for tr in table.xpath(".//tr"):
            cells = tr.xpath("./td")
            if len(cells) < 5:
                continue
            try:
                rank = int(" ".join(cells[0].xpath(".//text()")))
                finish_points = int(" ".join(cells[2].xpath(".//text()")))
                placement_points = int(" ".join(cells[3].xpath(".//text()")))
                total_points = int(" ".join(cells[4].xpath(".//text()")))
            except ValueError:
                continue
            names = cells[1].xpath(".//img/@alt")
            name = names[0].strip() if names else " ".join(cells[1].xpath(".//a//text()" )).strip()
            if not name or finish_points + placement_points != total_points:
                raise ValueError(f"Match {match_number}: source team or point totals failed validation.")
            rows.append({"team_name": name, "placement": rank, "kills": finish_points, "placement_points": placement_points, "total_points": total_points, "win": int(rank == 1)})
        if len(rows) == 16:
            break
    if len(rows) != 16 or sorted(row["placement"] for row in rows) != list(range(1, 17)):
        raise ValueError(f"Match {match_number}: expected one verified result for ranks 1–16; found {len(rows)} rows.")
    return {"match_id": f"{event['id']}_M{match_number:02d}", "tournament_id": event["id"], "stage": "Grand Finals", "match_number": match_number, "map": map_match.group(1).title(), "date": match_date}, rows


def collect() -> dict[str, pd.DataFrame]:
    matches, source_rows = [], []
    for event in EVENTS:
        for number in range(1, 19):
            url = f"https://www.16score.com/bgmi-series/{event['slug']}/{event['path']}/group-a/match-{number}/leaderboard"
            markup = fetch(url)
            match, rows = parse_match(markup, event, number)
            matches.append(match)
            for row in rows:
                source_rows.append({"match_id": match["match_id"], **row})
    frame = pd.DataFrame(source_rows)
    team_names = sorted(frame["team_name"].unique())
    if len(matches) != 54 or len(frame) != 864:
        raise ValueError(f"Expected 54 match scorecards and 864 team-match rows; got {len(matches)} matches and {len(frame)} rows.")
    # Exact published team labels are used as cross-event identities. Different
    # labels remain separate unless a verified alias is added explicitly.
    id_for = {name: "bgmi_" + re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") for name in team_names}
    tournament = pd.DataFrame([{"tournament_id": e["id"], "game": "BGMI", "tournament_name": e["name"], "season": "2026", "year": 2026, "region": "India", "stage": "Grand Finals"} for e in EVENTS])
    teams = pd.DataFrame([{"team_id": id_for[name], "team_name": name, "game": "BGMI", "region": "India"} for name in team_names])
    match_frame = pd.DataFrame(matches)
    stats = frame.assign(team_id=frame["team_name"].map(id_for)).drop(columns="team_name")
    # The scorecards do not supply player-by-match statistics or drop choices.
    players = pd.DataFrame(columns=["player_id", "player_name", "team_id", "game", "role", "active_from", "active_to"])
    player_stats = pd.DataFrame(columns=["match_id", "player_id", "team_id", "kills", "assists", "damage", "survival_time", "knocks", "deaths", "headshots", "role"])
    return {"tournaments": tournament, "teams": teams, "players": players, "matches": match_frame, "team_match_stats": stats, "player_match_stats": player_stats}


def write_metadata(accessed: str) -> None:
    sources_path = ROOT / "data" / "sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    sources.pop("16SCORE_BGIS_2026_GF", None)
    sources[SOURCE_ID] = {
        "source_name": "16score — BGIS, BMPS and BGMS 2026 Grand Finals match scorecards",
        "source_url": EVENTS[0]["home"],
        "accessed_date": accessed,
        "data_type": "public match-by-match team scorecards",
        "tournament": "BGIS 2026, BMPS 2026 and BGMI Masters Series Season 5 2026 Grand Finals",
        "official_source": False,
        "contains_structured_match_statistics": True,
        "used_for_bgmi_training": True,
        "usage_notes": "Third-party results source, attributed to 16score; not an official KRAFTON data feed. Public page terms do not grant a clear dataset redistribution license; verify terms before redistributing. Includes team rank, finish points, placement points, total points, map and match timestamp; no player-match or drop-location records. Team identity is matched across events by exact source label only; possible renamed rosters are not merged.",
    }
    sources_path.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    manifest = {
        "project_dataset_status": "loaded_from_public_third_party_scorecards",
        "last_checked": accessed,
        "datasets": [{
            "dataset_id": "bgmi_2026_grand_finals_team_match_scorecards",
            "source_id": SOURCE_ID,
            "game": "BGMI",
            "tournament": "BGIS 2026, BMPS 2026 and BGMI Masters Series Season 5 2026 Grand Finals",
            "tournaments": [e["name"] for e in EVENTS],
            "date_range": ["2026-03-27", "2026-09-06"],
            "collection_method": "setup_data.py retrieves and validates 54 public 16score match scorecards across three completed finals events",
            "license_status": "unclear; attributed for local research; check source terms before redistribution",
            "files": ["tournaments.csv", "teams.csv", "matches.csv", "team_match_stats.csv"],
            "original_columns": ["team name", "match rank", "finish points", "placement points", "total points", "map", "match start date"],
            "transformed_columns": ["tournament_id", "team_id", "match_id", "placement", "kills", "placement_points", "total_points", "win", "map", "date"],
            "transformations": ["finish points are stored as kills, as labelled by source scorecard", "win is derived from source match rank 1", "team IDs are stable slugs of source team names", "each match scorecard is checked for 16 teams, ranks 1–16, and points arithmetic"],
            "source_urls": [f"https://www.16score.com/bgmi-series/{e['slug']}/{e['path']}/group-a/match-{n}/leaderboard" for e in EVENTS for n in range(1, 19)],
        }],
        "limitations": ["Player-match stats are not present in the scorecards", "Historical drop locations are not present", "Third-party source reuse terms are unclear", "Team name changes and roster continuity cannot be verified from scorecards alone"],
    }
    path = ROOT / "data" / "metadata" / "dataset_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    try:
        bundle = collect()
        raw = ROOT / "data" / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        # Only replace normalized CSVs after all 18 upstream scorecards pass checks.
        for name, frame in bundle.items():
            frame.to_csv(raw / f"{name}.csv", index=False)
        write_metadata(date.today().isoformat())
        from src.database import import_csv_directory
        counts = import_csv_directory(raw)
    except (OSError, urllib.error.URLError, ValueError, ImportError) as exc:
        print(f"BGMI dataset setup could not complete: {exc}", file=sys.stderr)
        print("No records were invented. Check the source pages/network and retry.", file=sys.stderr)
        return 1
    print("Imported verified source rows into the existing SQLite database:")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
