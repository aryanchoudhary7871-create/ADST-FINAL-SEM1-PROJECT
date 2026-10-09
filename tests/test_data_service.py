import pandas as pd
from src.data_service import inspect_dataset, inspect_raw_directory, read_csv_resilient
from src.database import init_db, import_csv_directory
from src.validation import validate_bundle
from src.data_loader import SCHEMAS

def test_missing_data_is_unavailable_not_an_exception(tmp_path):
    db=tmp_path/"empty.sqlite"; raw=tmp_path/"raw"
    init_db(db)
    state=inspect_dataset(db,raw)
    assert state["status"]=="Unavailable"
    assert state["database_records"]==0
    assert "verified tournament dataset" in state["message"]

def test_headers_only_templates_are_not_treated_as_observations(tmp_path):
    raw=tmp_path/"raw"; raw.mkdir()
    (raw/"tournaments.csv").write_text("tournament_id,game,tournament_name,year\n",encoding="utf-8")
    scan=inspect_raw_directory(raw)
    assert scan["files"]["tournaments"]["rows"]==0
    assert scan["files"]["tournaments"]["missing_optional"]
    assert not scan["errors"]

def test_missing_required_columns_are_reported(tmp_path):
    raw=tmp_path/"raw"; raw.mkdir()
    (raw/"teams.csv").write_text("name,game\nExample,BGMI\n",encoding="utf-8")
    scan=inspect_raw_directory(raw)
    assert any("teams.csv" in issue and "team_id" in issue for issue in scan["errors"])

def test_csv_reader_handles_windows_encoding_and_keeps_zero_prefixed_ids(tmp_path):
    path=tmp_path/"teams.csv"
    path.write_bytes("team_id,team_name,game,region\n001,Équipe,BGMI,IN\n".encode("cp1252"))
    frame,encoding=read_csv_resilient(path)
    assert frame.loc[0,"team_id"]=="001"
    assert frame.loc[0,"team_name"]=="Équipe"
    assert encoding=="cp1252"

def test_unrecognized_generic_pubg_file_is_explained_not_loaded(tmp_path):
    raw=tmp_path/"raw"; raw.mkdir()
    pd.DataFrame({"matchId":["m1"],"groupId":["g1"],"winPlacePerc":[0.5]}).to_csv(raw/"train_V2.csv",index=False)
    scan=inspect_raw_directory(raw)
    assert "train_V2.csv" in scan["unrecognized_files"]
    assert any("no verified BGMI tournament/team mapping" in warning for warning in scan["warnings"])
    assert scan["rows"]==0

def test_import_allows_optional_columns_but_requires_source_provenance(tmp_path):
    raw=tmp_path/"raw"; raw.mkdir()
    (raw/"tournaments.csv").write_text("tournament_id,game,tournament_name,year\nT1,BGMI,Test event,2025\n",encoding="utf-8")
    (raw/"teams.csv").write_text("team_id,team_name,game\nA,Alpha,BGMI\n",encoding="utf-8")
    (raw/"matches.csv").write_text("match_id,tournament_id,date\nM1,T1,2025-01-01\n",encoding="utf-8")
    (raw/"team_match_stats.csv").write_text("match_id,team_id\nM1,A\n",encoding="utf-8")
    with __import__("pytest").raises(ValueError,match="source metadata"):
        import_csv_directory(raw,tmp_path/"target.sqlite")

def test_empty_import_never_erases_existing_database(tmp_path):
    raw=tmp_path/"raw"; raw.mkdir(); db=tmp_path/"preserve.sqlite"; init_db(db)
    import sqlite3
    with sqlite3.connect(db) as connection:
        connection.execute("INSERT INTO tournaments(tournament_id,game,tournament_name,year) VALUES('KEEP','BGMI','Preserve',2025)")
    with __import__("pytest").raises(ValueError,match="database was left unchanged"):
        import_csv_directory(raw,db)
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tournaments").fetchone()[0]==1

def test_validator_reports_missing_columns_without_throwing():
    malformed={name:pd.DataFrame({"unexpected":["x"]}) for name in SCHEMAS}
    reports=validate_bundle(malformed)
    assert len(reports)==len(SCHEMAS)
    assert all(report.missing_columns for report in reports)

def test_validator_catches_duplicates_bad_dates_and_invalid_foreign_keys():
    bundle={name:pd.DataFrame(columns=columns) for name,columns in SCHEMAS.items()}
    bundle["tournaments"]=pd.DataFrame([{"tournament_id":"T","game":"BGMI","tournament_name":"Event","year":2025}])
    bundle["teams"]=pd.DataFrame([{"team_id":"A","team_name":"Alpha","game":"BGMI"}])
    bundle["matches"]=pd.DataFrame([{"match_id":"M","tournament_id":"MISSING","date":"not-a-date"}])
    bundle["team_match_stats"]=pd.DataFrame([{"match_id":"M","team_id":"UNKNOWN"}])
    reports=validate_bundle(bundle)
    assert any("match dates" in error for report in reports for error in report.errors)
    assert any("unknown tournament" in error for report in reports for error in report.errors)
    assert any("unknown team_id" in error for report in reports for error in report.errors)
