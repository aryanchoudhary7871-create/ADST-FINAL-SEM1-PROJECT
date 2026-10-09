from src.data_loader import load_bundle
from src.feature_engineering import MODEL_FEATURES, build_training_frame

def test_current_match_outcomes_are_not_predictor_columns():
    forbidden={"placement","placement_points","kills","damage","survival_time","win","drop_location","total_points"}
    assert forbidden.isdisjoint(MODEL_FEATURES)
    assert "prior_kills_last5" in MODEL_FEATURES

def test_feature_builder_does_not_invent_rows_for_empty_sources():
    import pandas as pd
    from src.database import SCHEMAS
    empty={name:pd.DataFrame(columns=columns) for name,columns in SCHEMAS.items()}
    assert build_training_frame(empty).empty
