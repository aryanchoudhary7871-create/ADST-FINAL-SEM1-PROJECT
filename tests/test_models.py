import pandas as pd
import pytest
from src.data_loader import load_bundle
from src.model_utils import chronological_split
from src.prediction import InsufficientHistoryError, load_artifact, next_match_features

def test_chronological_holdout_keeps_later_dates_in_test():
    # Generic ordered dates test the split helper; this fixture is not esports data.
    dates=pd.date_range("2024-01-01",periods=10,freq="D",tz="UTC")
    frame=pd.DataFrame({"date":dates,"value":range(10)})
    train,test,cutoff=chronological_split(frame)
    assert train.date.max()<test.date.min()
    assert pd.Timestamp(cutoff)>=test.date.min()

def test_cold_start_returns_no_prediction():
    with pytest.raises(InsufficientHistoryError,match="Insufficient historical data"):
        next_match_features(load_bundle(),"missing-tournament","missing-team")

def test_absent_model_artifact_is_handled(tmp_path,monkeypatch):
    import src.prediction as prediction
    monkeypatch.setattr(prediction,"MODELS_ROOT",tmp_path)
    assert load_artifact("strategy") is None

def test_unreadable_model_artifact_is_handled(tmp_path,monkeypatch):
    import src.prediction as prediction
    monkeypatch.setattr(prediction,"MODELS_ROOT",tmp_path)
    model_dir=prediction.model_directory("BGMI")
    model_dir.mkdir()
    (model_dir/"strategy_model.pkl").write_bytes(b"not a valid model artifact")
    assert load_artifact("strategy") is None
