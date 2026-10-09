from pathlib import Path
import app as webapp
from src.database import init_db

def client(tmp_path):
    db = tmp_path / "app-test.sqlite"
    init_db(db)
    webapp.app.config.update(TESTING=True, DATABASE=db)
    return webapp.app.test_client()

def test_home_loads_empty_sqlite_database(tmp_path):
    response = client(tmp_path).get("/")
    assert response.status_code == 200
    assert b"Strategy, shaped" in response.data
    assert b"SQLite records" in response.data

def test_prediction_displays_missing_verified_data(tmp_path):
    response = client(tmp_path).get("/predict")
    assert response.status_code == 200
    assert b"Dataset not available yet" in response.data

def test_data_quality_page_and_health_endpoint(tmp_path):
    test_client = client(tmp_path)
    assert test_client.get("/data").status_code == 200
    assert test_client.get("/api/health").json["status"] == "ok"

def test_team_and_player_pages_empty_state(tmp_path):
    test_client = client(tmp_path)
    assert b"No team records yet" in test_client.get("/teams").data
    assert b"Player-level data unavailable" in test_client.get("/players").data

def test_requested_routes_and_dependent_apis_survive_empty_dataset(tmp_path):
    test_client=client(tmp_path)
    for path in ["/prediction","/team","/player","/model-performance","/data-quality"]:
        assert test_client.get(path).status_code==200
    assert test_client.get("/api/games").status_code==200
    assert test_client.get("/api/tournaments?game=BGMI").json==[]
    assert test_client.get("/api/teams?game=BGMI&tournament_id=unknown").json==[]
    response=test_client.post("/api/predict",json={"game":"BGMI"})
    assert response.status_code==400
    assert "tournament and team" in response.json["error"]

def test_prediction_api_returns_actionable_json_for_unexpected_errors(tmp_path,monkeypatch):
    test_client=client(tmp_path)
    def fail_prediction(*args,**kwargs):
        raise RuntimeError("internal inference detail")
    monkeypatch.setattr(webapp,"predict_team",fail_prediction)

    response=test_client.post("/api/predict",json={"game":"BGMI","tournament_id":"event","team_id":"team"})

    assert response.status_code==500
    assert response.is_json
    assert "Check the application log" in response.json["error"]
    assert "internal inference detail" not in response.json["error"]

def test_home_shows_data_status_and_expected_format(tmp_path):
    response=client(tmp_path).get("/")
    assert b"DATA STATUS" in response.data
    assert b"data/raw/" in response.data
    assert b"0" in response.data

def test_existing_sqlite_table_with_wrong_schema_does_not_crash_pages(tmp_path):
    import sqlite3
    db=tmp_path/"broken-schema.sqlite"; init_db(db)
    with sqlite3.connect(db) as connection:
        connection.execute("DROP TABLE teams")
        connection.execute("CREATE TABLE teams(name TEXT)")
    webapp.app.config.update(TESTING=True,DATABASE=db)
    test_client=webapp.app.test_client()
    assert test_client.get("/").status_code==200
    response=test_client.get("/data-quality")
    assert response.status_code==200
    assert b"required columns missing" in response.data


def test_recommendation_summary_includes_tactical_and_risk_guidance():
    from src.recommendations import generate_recommendations, summarize_prediction_signal

    prediction = {
        "historical_matches": 6,
        "historical_stats": {
            "avg_placement": 11.5,
            "avg_kills": 4.0,
            "avg_damage": 160.0,
            "avg_survival_time": 180.0,
            "avg_points": 10.0,
            "wins": 1,
            "recent_placements": [12, 15, 11, 16, 14],
            "recent_kills": [5, 3, 2, 6, 4],
            "recent_points": [12, 10, 8, 9, 6],
            "placement_trend": "declining",
        },
        "predictions": {
            "strategy": {"label": "Aggressive", "confidence": 0.72},
            "win": {"probability": 0.64},
        },
        "team_context": {"map_name": "Erangel", "stage": "League Stage"},
        "feature_importance": [{"feature": "damage", "importance": 0.41}],
    }

    recs = generate_recommendations(prediction)
    text = "\n".join(item["text"] if isinstance(item, dict) else item for item in recs)
    summary = summarize_prediction_signal(prediction)

    assert any("Erangel" in item["text"] for item in recs if isinstance(item, dict))
    assert any("risk" in item["text"].lower() for item in recs if isinstance(item, dict))
    assert summary["confidence_label"] in {"high confidence", "volatile trend", "low data"}
    assert summary["risk_warning"]


def test_recommendations_include_team_improvement_guidance():
    from src.recommendations import generate_recommendations

    prediction = {
        "historical_matches": 9,
        "historical_stats": {
            "avg_placement": 7.2,
            "avg_kills": 4.5,
            "avg_damage": 180.0,
            "avg_survival_time": 250.0,
            "avg_points": 12.0,
            "wins": 2,
            "recent_placements": [7, 8, 6, 9, 5],
            "recent_kills": [4, 5, 6, 3, 5],
            "recent_points": [12, 11, 14, 9, 15],
            "placement_trend": "stable",
        },
        "predictions": {
            "strategy": {"label": "Balanced", "confidence": 0.81},
            "win": {"probability": 0.67},
        },
        "team_context": {"map_name": "Miramar", "stage": "League Stage"},
    }

    recs = generate_recommendations(prediction)
    text = "\n".join(item["text"] if isinstance(item, dict) else item for item in recs)

    assert "what to improve" in text.lower()
    assert "become a stronger team" in text.lower()
