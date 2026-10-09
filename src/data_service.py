"""Centralized, non-fatal dataset inspection for the Flask app and CLI."""
from pathlib import Path
import pandas as pd
from src.database import DB_PATH, SCHEMAS, load_bundle
from src.validation import validate_bundle, REQUIRED

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SUPPORTED_FILES = {name: f"{name}.csv" for name in SCHEMAS}
ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

def read_csv_resilient(path, nrows=None):
    """Read common Windows/Excel CSV encodings without changing source files."""
    failures = []
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False, nrows=nrows,
                                dtype={"tournament_id":"string", "team_id":"string", "player_id":"string", "match_id":"string"}), encoding
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            failures.append(f"{encoding}: {exc}")
    raise ValueError("Could not parse this CSV with UTF-8, UTF-8 BOM, Windows-1252, or Latin-1. " + " | ".join(failures))

def inspect_raw_directory(directory=RAW_DIR):
    directory = Path(directory)
    files, frames, errors, warnings = {}, {}, [], []
    for table, filename in SUPPORTED_FILES.items():
        path = directory / filename
        item = {"file": filename, "exists": path.is_file(), "rows": 0, "encoding": None, "missing_required": [], "missing_optional": [], "error": None}
        if path.is_file():
            try:
                frame, encoding = read_csv_resilient(path)
                item["rows"] = int(len(frame)); item["encoding"] = encoding
                item["missing_required"] = sorted(set(REQUIRED[table]) - set(frame.columns))
                item["missing_optional"] = sorted(set(SCHEMAS[table]) - set(frame.columns) - set(REQUIRED[table]))
                if item["missing_required"]:
                    item["error"] = "Missing required columns: " + ", ".join(item["missing_required"])
                    errors.append(f"{filename}: {item['error']}")
                elif item["missing_optional"]:
                    warnings.append(f"{filename}: optional columns absent and will be treated as unavailable: " + ", ".join(item["missing_optional"]))
                    for col in item["missing_optional"]: frame[col] = pd.NA
                frames[table] = frame
            except (OSError, ValueError) as exc:
                item["error"] = str(exc); errors.append(f"{filename}: {exc}")
        files[table] = item
    expected_names = set(SUPPORTED_FILES.values())
    unrecognized = []
    for path in sorted(directory.glob("*.csv")) if directory.is_dir() else []:
        if path.name in expected_names: continue
        try:
            header, _ = read_csv_resilient(path, nrows=0)
            cols = set(header.columns)
            if {"matchId", "groupId", "winPlacePerc"}.issubset(cols):
                message = f"{path.name} is a generic PUBG match dataset (matchId/groupId/winPlacePerc), not normalized professional esports data. It has no verified BGMI tournament/team mapping and is not imported as BGMI history."
            else:
                message = f"{path.name} is not one of the six supported normalized CSV tables and was not loaded."
            warnings.append(message)
            unrecognized.append(path.name)
        except (OSError, ValueError) as exc:
            warnings.append(f"Could not inspect {path.name}: {exc}")
    # Identify a common incompatible input explicitly. It is match/player data,
    # but it has no tournament/team foreign keys and cannot satisfy this schema.
    generic = directory / "raw_data.csv"
    if generic.exists() and generic.name not in unrecognized and not any(x["rows"] for x in files.values()):
        warnings.append("raw_data.csv is not one of the normalized esports tables. Generic PUBG player rows cannot be treated as BGMI tournament/team history without verified event and team mappings.")
    loaded_rows = sum(info["rows"] for info in files.values())
    raw_bundle = {name: frames.get(name, pd.DataFrame(columns=cols)) for name, cols in SCHEMAS.items()}
    raw_reports = [report.to_dict() for report in validate_bundle(raw_bundle)]
    raw_validation_errors = [f"{r['table']}: {'; '.join(r['errors'])}" for r in raw_reports if not r["valid"] and r["rows"]]
    errors.extend(raw_validation_errors)
    return {"directory": str(directory), "files": files, "rows": loaded_rows, "errors": errors, "warnings": warnings, "unrecognized_files": unrecognized, "frames": frames, "reports": raw_reports, "bundle": raw_bundle}

def inspect_dataset(db_path=DB_PATH, raw_dir=RAW_DIR):
    raw = inspect_raw_directory(raw_dir)
    db_error = None
    try:
        database = load_bundle(db_path)
        reports = [report.to_dict() for report in validate_bundle(database)]
        counts = {name: len(frame) for name, frame in database.items()}
    except Exception as exc:
        # Keep the dashboard usable if an existing database is damaged.
        database = {name: pd.DataFrame(columns=cols) for name, cols in SCHEMAS.items()}
        reports = []
        counts = {name: 0 for name in SCHEMAS}
        db_error = str(exc)
    db_records = sum(counts.values())
    issues = list(raw["errors"])
    if db_error: issues.append("SQLite database could not be read: " + db_error)
    if any(not r["valid"] for r in reports):
        issues.extend(e for r in reports if not r["valid"] for e in r["errors"])
        issues.extend(f"{r['table']}: required columns missing: {', '.join(r['missing_columns'])}" for r in reports if r["missing_columns"])
    from src.source_registry import source_metadata_issues
    if db_records:
        issues.extend(source_metadata_issues(database))
    raw_has_model_data = not raw["frames"].get("team_match_stats", pd.DataFrame()).empty
    db_has_model_data = counts.get("team_match_stats", 0) > 0
    if raw_has_model_data:
        issues.extend(source_metadata_issues(raw["bundle"]))
    if issues: status = "Incomplete"
    elif db_has_model_data or raw_has_model_data: status = "Ready"
    elif db_records or raw["rows"]: status = "Incomplete"
    else: status = "Unavailable"
    messages = []
    if status == "Unavailable":
        messages.append("Historical dataset unavailable. Add a verified tournament dataset to enable ML predictions.")
    elif status == "Incomplete":
        messages.append("Dataset needs attention. Review the file-specific errors before importing or training.")
    else:
        messages.append("Dataset records are present. Review validation and source provenance before training.")
    return {"status": status, "message": messages[0], "database_path": str(db_path), "database_counts": counts,
            "database_records": db_records, "database_reports": reports, "raw": raw, "issues": issues,
            "warnings": raw["warnings"], "supported_files": SUPPORTED_FILES,
            "available_features": ["match date and stage", "map and drop location", "team placement and points", "kills, assists, damage and survival", "player form and roster"]}
