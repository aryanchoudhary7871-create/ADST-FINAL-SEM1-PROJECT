# Machine Learning-Based Strategic Prediction in BGMI Esports

[![CI](https://github.com/aryanchoudhary7871-create/ADST-FINAL-SEM1-PROJECT/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanchoudhary7871-create/ADST-FINAL-SEM1-PROJECT/actions/workflows/ci.yml)

BGMI-only Flask application with SQLite, source-aware validation, chronological team-match training, and tournament/team prediction flows. No esports statistics or metrics are fabricated.

## BGMI data and live-match cutoff

The ZIP includes normalized scorecards from three BGMI 2026 Grand Finals events, a populated SQLite database, and trained model artifacts. To refresh the source and retrain, run:

```powershell
python setup_data.py
python validate_data.py
python train.py --game BGMI
python app.py
```

`setup_data.py` retrieves and validates 18 scorecards each from [BGIS 2026](https://www.16score.com/bgmi-series/bgis-2026/points-table), [BMPS 2026](https://www.16score.com/bgmi-series/bmps-2026/points-table), and [BGMI Masters Series Season 5 2026](https://www.16score.com/bgmi-series/bgms-2026/points-table). The current import contains 54 matches, 864 team-match records, and 34 exact team labels. Team form carries across events only when the source uses the same exact team name; renamed teams/rosters are not silently merged.

The prediction form provides a **Predict before** cutoff for any recorded match, plus a next-match option. A cutoff includes only matches completed before that match and carries exact-label team history forward across earlier events. This is a pre-match forecast based on completed scorecards, not live game telemetry or in-match rotation/drop instructions. Scorecards lack verified player-by-player performance, drop locations, and zone/rotation telemetry, so those predictions remain unavailable. Reuse terms for this third-party dataset are unclear; attribution is included, and normalized data should not be redistributed without checking the source terms.

Internet access and `lxml` are required for the setup download. If the upstream page changes or is unavailable, setup stops without inventing records. The user-supplied Kaggle PUBG PC archive is not imported because this project is BGMI-only.

## Installation

From the extracted project folder in PowerShell (the project ZIP keeps `requirements.txt` and `app.py` at its root):

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Tests and continuous integration

Run the test suite from the project root:

```powershell
python -m pytest -q
```

GitHub Actions runs the same test suite on pushes and pull requests.

## Running Flask

```powershell
python validate_data.py
python app.py
```

Open <http://127.0.0.1:5000>. Flask provides the local web interface; SQLite stores records in `data/esports.db` and requires no separate database server. The app starts even when the database or source dataset is unavailable and reports the issue in **Data Status**. A damaged database is not deleted or replaced automatically. For deployment, set a private `SECRET_KEY` and serve Flask through a production WSGI server.

## Why the dataset was unavailable

The original 0-row state happened because the project contained only six header-only CSV templates and an empty SQLite database. The submitted Kaggle PUBG archive contains ordinary PUBG PC match data, not verified BGMI esports, so it is deliberately excluded. The project now imports a verified BGIS 2026 Grand Finals team-scorecard source instead.

The dashboard now names the state, shows database and staged CSV row counts, scans expected files and headers, reports required versus optional columns, checks encoding/date/numeric/duplicate/relationship issues, and explains how to import. UTF-8, UTF-8 BOM, Windows-1252, and Latin-1 are supported. IDs are loaded as text so values with leading zeroes are retained.

## Dataset setup and data schema

Place the following normalized CSV files in the project-relative `data/raw/` folder:

| File | Required fields | Examples of optional fields |
|---|---|---|
| `tournaments.csv` | `tournament_id, game, tournament_name, year` | `season, region, stage` |
| `teams.csv` | `team_id, team_name, game` | `region` |
| `players.csv` | `player_id, player_name, team_id, game` | `role, active_from, active_to` |
| `matches.csv` | `match_id, tournament_id, date` | `stage, match_number, map` |
| `team_match_stats.csv` | `match_id, team_id` | placement/points, kills, assists, damage, survival, drop and engagement fields |
| `player_match_stats.csv` | `match_id, player_id, team_id` | kills, assists, damage, survival, knocks, deaths, headshots, role |

Exact full schemas are present in the header-only CSV templates and `src/database.py`. Optional columns may be omitted and will remain unavailable (NULL). Required identifiers, valid ISO-compatible match dates, nonnegative numeric statistics, unique IDs, and foreign-key relationships are checked. `win` and `top_5` must be 0 or 1.

Record the source URL/name, accessed date, data type, tournament, official status, license/usage restrictions, collection method, game, and files in `data/sources.json` and `data/metadata/dataset_manifest.json`. Do not label a source official unless it comes from the organizer/publisher. Preserve the source's usage terms.

## Importing data

Validate the staged files and current database, then import explicitly:

```powershell
python validate_data.py
python import_data.py --source-dir data/raw
```

The importer accepts missing optional columns, rejects missing required fields or broken relationships, requires complete source metadata for nonempty data, and writes all tables transactionally into SQLite. It replaces prior normalized records only after validation succeeds. Training reads SQLite, not arbitrary CSVs, and repeats source/provenance checks.

## Training

```powershell
python train.py --game BGMI
```

Separate strategy, drop, win-probability, and placement models are trained only when supported by sufficient observations and labels. Features use prior matches across tournaments for exact-label team identities; same-match outcomes are excluded. Evaluation uses chronological holdout and date-grouped time-series cross-validation. A team needs at least five completed matches before the selected cutoff. Outputs and metrics are stored under `models/<game>/`.

## Prediction and routes

The BGMI prediction page follows Tournament → Team → Predict before. Its selectors use JSON endpoints and only offer records found in SQLite. Map/stage choices come from the selected tournament's match records. The API accepts an optional `before_match_number` cutoff and returns a helpful error if fields, history, or trained models are unavailable. Drop prediction is unavailable for BGMI because no verified drop data is provided.

- Pages: `/`, `/prediction` (also `/predict`), `/team` (also `/teams`), `/player` (also `/players`), `/model-performance` (also `/models`), `/data-quality`.
- APIs: `/api/health`, `/api/games`, `/api/tournaments?game=BGMI`, `/api/teams?game=BGMI&tournament_id=...`, `/api/contexts`, `/api/predict`.
- Recent prediction requests are saved in `prediction_history` in SQLite.

## Troubleshooting

- **Dataset unavailable / 0 rows:** run `python setup_data.py` to retrieve and validate the published 2026 BGIS, BMPS, and BGMS Grand Finals scorecards. The app will not synthesize records.
- **Generic `train_V2.csv` is ignored:** that public PUBG dataset does not contain verified BGMI tournament/team relationships. It cannot support the tournament selection and strategic team workflow as-is.
- **Missing required columns:** compare each CSV header to its template under `data/raw/`; optional fields can be omitted.
- **Source/provenance error:** complete both source JSON files before importing/training.
- **SQLite path:** default is the project-relative `data/esports.db`; set `ESPORTS_DB_PATH` to select a different SQLite file.
- **Invalid or damaged database:** the UI displays a degraded data state and does not overwrite the file. Preserve it before performing manual repair.

## Model performance and limitations

Current chronological holdout metrics across 3 events: strategy Random Forest accuracy 65.6% and weighted F1 0.655; calibrated Random Forest WWCD ROC-AUC 0.506, log loss 0.241, Brier score 0.060; placement Random Forest MAE 3.99 places and RMSE 4.74. These remain experimental estimates from three finals events. WWCD is rare and its ROC-AUC is near chance; high 93.8% accuracy mostly reflects the rarity of winning, not strong prediction quality. Strategy labels are broad outcome-derived play styles, not tactical instructions. Drop predictions, player performance, and live telemetry remain unavailable. Third-party source reuse terms are unclear, so redistribution should wait for terms confirmation.

## Data sources

Training rows come from 16score's public match scorecards for [BGIS 2026](https://www.16score.com/bgmi-series/bgis-2026/points-table), [BMPS 2026](https://www.16score.com/bgmi-series/bmps-2026/points-table), and [BGMS Season 5 2026](https://www.16score.com/bgmi-series/bgms-2026/points-table). KRAFTON India's [official esports history](https://krafton.in/esports/) verifies event context but is not the training data source. The scorecard provider is third-party; current reuse rights are unclear.

## Project structure

```text
app.py                         Flask routes and API
src/data_service.py            centralized CSV/database inspection
src/database.py                SQLite schema and validated CSV import
src/validation.py              schema, value, key and relationship checks
src/feature_engineering.py      leakage-aware time-ordered features
src/*_model.py                 strategy/drop/win/placement training
src/prediction.py              cold-start checks and inference
templates/                      Flask/Jinja pages
static/css, static/js           responsive UI and dependent selectors
data/raw/                       normalized CSV headers
data/metadata/                  dataset manifest and provenance
models/                         per-game model locations/metrics
tests/                          application, data and modeling tests
```

See [data/README.md](data/README.md) for collection notes. Code is MIT licensed; dataset terms belong to each data source.
