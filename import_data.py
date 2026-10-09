"""Validate and import normalized source CSVs into the local SQLite database."""
import argparse
from pathlib import Path
from src.database import import_csv_directory, DB_PATH

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source-dir", type=Path, default=ROOT / "data" / "raw")
parser.add_argument("--database", type=Path, default=DB_PATH)
args = parser.parse_args()
try:
    counts = import_csv_directory(args.source_dir, args.database)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print(f"Imported validated records into {args.database}")
for table, count in counts.items(): print(f"  {table}: {count}")
