import pandas as pd
from src.data_loader import load_bundle
from src.validation import validate_bundle, validate_table

def test_empty_templates_are_not_treated_as_loaded_history():
    from src.database import SCHEMAS
    bundle={name:pd.DataFrame(columns=columns) for name,columns in SCHEMAS.items()}
    assert all(frame.empty for frame in bundle.values())
    reports=validate_bundle(bundle)
    assert all(r.valid for r in reports)

def test_optional_fields_can_be_absent_from_source_schema():
    minimal=pd.DataFrame(columns=["match_id","team_id"])
    report=validate_table("team_match_stats",minimal)
    assert report.valid
    assert "drop_location" in report.optional_columns_missing

def test_negative_measurements_are_flagged():
    # Isolated schema-validation fixture only; it is not written as match data.
    row={"match_id":"unit","team_id":"unit","placement":1,"kills":-1}
    report=validate_table("team_match_stats",pd.DataFrame([row]))
    assert not report.valid
    assert report.invalid_rows==1
