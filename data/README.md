# Data management and provenance

The project setup imports BGIS 2026 Grand Finals team scorecards into the normalized CSV files and SQLite. `python setup_data.py` refreshes the source records; it does not create data when the public source is unavailable.

## Sources checked for this project

- KRAFTON India competition rulebook: <https://www.kraftonindiaesports.com/rulebook.pdf> — official rules/context, not structured match-stat records; not used for training.
- KRAFTON esports history: <https://krafton.in/esports/> — official event context, not a normalized results feed; not used for training.
- User supplied a generic PUBG match dataset archive. It lacks verified tournament and team identity needed for BGMI esports analysis and is therefore excluded from BGMI training.

## Recording future datasets

Before adding records, preserve the source name, URL, access date, data type, game, event/tournament, collection method, license/usage restrictions, and included files in `sources.json` and `metadata/dataset_manifest.json`. Never mark a source official unless it is published by the event organizer/game publisher. Never infer tournament IDs, teams, or player records from unrelated datasets.

## Normalized CSV import

The current BGIS records are already normalized. If replacing/extending the dataset, keep these CSV schemas:

- `tournaments.csv`: tournament ID, game, title, season, year, region, stage.
- `teams.csv`: stable team ID, team name, game, region.
- `players.csv`: player ID/name, team, game, role, roster dates.
- `matches.csv`: match ID, tournament, stage, match number, map, ISO date.
- `team_match_stats.csv`: match/team, placement, points, kills, assists, survival, damage, flags and strategy context.
- `player_match_stats.csv`: match/player/team, kills, assists, damage, survival, knocks, deaths, headshots and role.

To refresh the BGIS dataset, run `python setup_data.py`; then run `python validate_data.py`. For a different verified source, run `python import_data.py --source-dir data/raw`. The import checks required columns, invalid values, duplicate keys and foreign-key relationships, then replaces SQLite records in one transaction. It refuses nonempty datasets without a complete source record. Training repeats source validation before producing models. Unavailable values should remain empty; do not replace them with invented zeros. Keep raw source downloads outside processed/model artifacts and retain applicable attribution and access restrictions.

## Storage and processing

The app's normalized database is `esports.db` (SQLite). `src/database.py` defines keys and foreign keys. Train-time features are generated from past matches and written to `data/processed/`; same-match outcome fields are never model inputs. Model artifacts and evaluation metrics are saved under `models/<game>/`. Retain a copy of source attribution alongside any redistributed data. Delete/rebuild SQLite only after preserving any user-imported records.
# Current BGMI source setup

`python setup_data.py` downloads and normalizes 18 BGIS 2026 Grand Finals team scorecards published by 16score, then imports the records into SQLite. Source attribution and transformations are recorded in `sources.json` and `metadata/dataset_manifest.json` after a successful import.

The source is third-party and its reuse license is unclear. It exposes exact team match rank and finish/placement point components, but not verified individual match player statistics or drop locations. The setup leaves those values absent rather than creating them. The user's supplied PUBG PC Kaggle dataset is not BGMI and is excluded.

If source pages cannot be fetched, existing project data is left unchanged. See the root README for setup and run commands.
