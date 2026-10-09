"""Inspect normalized CSV source files and SQLite records without crashing on missing data."""
import argparse
from pathlib import Path
from src.database import DB_PATH
from src.data_service import inspect_dataset, RAW_DIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--database", type=Path, default=DB_PATH)
    args = parser.parse_args()
    state = inspect_dataset(args.database, args.source_dir)
    print(f"Dataset status: {state['status']}")
    print(state["message"])
    print(f"SQLite: {state['database_path']} ({state['database_records']} records)")
    print(f"CSV source directory: {state['raw']['directory']} ({state['raw']['rows']} records)")
    for table, item in state["raw"]["files"].items():
        print(f"{item['file']}: {'present' if item['exists'] else 'missing'}, rows={item['rows']}, encoding={item['encoding'] or '—'}")
        if item["missing_required"]: print("  ERROR: missing required columns: " + ", ".join(item["missing_required"]))
        if item["missing_optional"]: print("  INFO: optional columns absent: " + ", ".join(item["missing_optional"]))
        if item["error"]: print("  ERROR: " + item["error"])
    for warning in state["warnings"]: print("WARNING: " + warning)
    for issue in state["issues"]: print("ERROR: " + issue)
    if state["status"] == "Unavailable":
        print("No historical rows were found. Add source-attributed normalized CSV files, then import them to SQLite.")
    elif state["status"] == "Incomplete":
        raise SystemExit(1)
