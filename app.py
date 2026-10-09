"""Flask web application backed by SQLite."""
from pathlib import Path
import json
import os
import sqlite3
import pandas as pd
import yaml
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from src.database import init_db, connect, DB_PATH, load_bundle as load_db_bundle, SCHEMAS
from src.validation import validate_bundle
from src.source_registry import source_metadata_issues
from src.prediction import predict_team, InsufficientHistoryError, model_directory
from src.data_loader import scope_bundle
from src.data_service import inspect_dataset

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "local-development-key-change-before-deployment")
app.config["DATABASE"] = Path(os.environ.get("ESPORTS_DB_PATH", str(DB_PATH)))
try:
    init_db(app.config["DATABASE"])
    database_startup_error = None
except (OSError, sqlite3.DatabaseError) as exc:
    # Do not delete/replace a damaged user database during startup.
    database_startup_error = str(exc)
    app.logger.error("SQLite initialization failed; pages will show data status: %s", exc)
GAMES = yaml.safe_load((ROOT / "config" / "games.yaml").read_text(encoding="utf-8"))
try:
    startup_status = inspect_dataset(app.config["DATABASE"])
    app.logger.info("Dataset startup status: %s (%s SQLite records)", startup_status["status"], startup_status["database_records"])
except Exception as exc:
    app.logger.error("Dataset inspection failed during startup: %s", exc)

def bundle():
    try:
        loaded=load_db_bundle(app.config["DATABASE"])
        return {name: frame.reindex(columns=columns) for name,columns in SCHEMAS.items() for frame in [loaded.get(name)]}
    except Exception as exc:
        app.logger.error("SQLite dataset could not be read: %s", exc)
        import pandas as pd
        return {name: pd.DataFrame(columns=columns) for name, columns in SCHEMAS.items()}
def game_config(game): return GAMES.get(game, GAMES["BGMI"])
def metrics_for(game):
    path = model_directory(game) / "metrics.json"
    try: return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError): return {}

@app.context_processor
def common_context(): return {"games": GAMES, "active_game": request.args.get("game", "BGMI")}

@app.get("/")
def home():
    data = bundle()
    counts = {key: len(value) for key, value in data.items()}
    active_games = sorted(data["tournaments"]["game"].dropna().unique().tolist()) if not data["tournaments"].empty else []
    return render_template("home.html", counts=counts, active_games=active_games, data_status=inspect_dataset(app.config["DATABASE"]))

@app.route("/prediction", methods=["GET", "POST"])
@app.route("/predict", methods=["GET", "POST"])
def prediction():
    data = bundle(); selected_game = request.values.get("game", "BGMI")
    tournaments = data["tournaments"]
    if not tournaments.empty: tournaments = tournaments[tournaments.game.astype(str).str.casefold() == selected_game.casefold()]
    tournament_id = request.values.get("tournament_id", "")
    teams = data["teams"]
    if not teams.empty: teams = teams[teams.game.astype(str).str.casefold() == selected_game.casefold()]
    if tournament_id and not teams.empty and not data["matches"].empty:
        mids = set(data["matches"].loc[data["matches"].tournament_id.astype(str) == str(tournament_id), "match_id"].astype(str))
        present = set(data["team_match_stats"].loc[data["team_match_stats"].match_id.astype(str).isin(mids), "team_id"].astype(str)) if not data["team_match_stats"].empty else set()
        teams = teams[teams.team_id.astype(str).isin(present)]
    contexts=data["matches"]
    if not contexts.empty and tournament_id:
        contexts=contexts[contexts.tournament_id.astype(str)==str(tournament_id)]
    map_options=sorted(contexts["map"].dropna().astype(str).unique().tolist()) if not contexts.empty and "map" in contexts else []
    stage_options=sorted(contexts["stage"].dropna().astype(str).unique().tolist()) if not contexts.empty and "stage" in contexts else []
    match_options=[]
    if not contexts.empty and "match_number" in contexts:
        match_options=sorted(pd.to_numeric(contexts["match_number"],errors="coerce").dropna().astype(int).unique().tolist())
    next_match_number=(max(match_options)+1) if match_options else 1
    result = None
    if request.method == "POST":
        team_id = request.form.get("team_id", "")
        try:
            scoped = scope_bundle(data, selected_game)
            before_number=request.form.get("before_match_number")
            result = predict_team(scoped, tournament_id, team_id, request.form.get("stage") or "Unknown", request.form.get("map") or "Unknown", game=selected_game, before_match_number=int(before_number) if before_number else None)
            with connect(app.config["DATABASE"]) as con:
                con.execute("INSERT INTO prediction_history(game,tournament_id,team_id,payload_json) VALUES(?,?,?,?)", (selected_game, tournament_id, team_id, json.dumps(result)))
            flash("Prediction generated from the selected team's completed match history.", "success")
        except (InsufficientHistoryError, ValueError) as exc: flash(str(exc), "warning")
        except Exception as exc: flash(f"Prediction unavailable: {exc}", "warning")
    return render_template("prediction.html", tournaments=tournaments.to_dict("records"), teams=teams.to_dict("records"), tournament_id=tournament_id, selected_game=selected_game, result=result, config=game_config(selected_game), data_ready=not data["team_match_stats"].empty, map_options=map_options, stage_options=stage_options, match_options=match_options, next_match_number=next_match_number, selected_before_match=request.values.get("before_match_number", str(next_match_number)))

@app.get("/teams")
@app.get("/team")
def teams_page():
    data = bundle(); rows=[]
    if not data["team_match_stats"].empty and not data["teams"].empty:
        stats=data["team_match_stats"].groupby("team_id",as_index=False).agg(matches=("match_id","nunique"),average_kills=("kills","mean"),average_placement=("placement","mean"),wins=("win","sum"))
        rows=data["teams"].merge(stats,on="team_id",how="inner").to_dict("records")
    return render_template("teams.html", rows=rows)

@app.get("/players")
@app.get("/player")
def players_page():
    data=bundle(); rows=[]
    if not data["player_match_stats"].empty:
        agg=data["player_match_stats"].groupby("player_id",as_index=False).agg(matches=("match_id","nunique"),kills=("kills","mean"),damage=("damage","mean"),assists=("assists","mean"))
        rows=data["players"].merge(agg,on="player_id",how="inner").merge(data["teams"][["team_id","team_name"]],on="team_id",how="left").to_dict("records")
    return render_template("players.html", rows=rows)

@app.get("/performance")
@app.get("/models")
@app.get("/model-performance")
def performance(): return render_template("performance.html", metrics=metrics_for(request.args.get("game","BGMI")))

@app.get("/data")
@app.get("/data-quality")
def data_quality():
    data=bundle(); dataset_status=inspect_dataset(app.config["DATABASE"]); reports=dataset_status["database_reports"]; source_issues=source_metadata_issues(data)
    try:
        with connect(app.config["DATABASE"]) as con:
            history=[dict(r) for r in con.execute("SELECT id,game,tournament_id,team_id,created_at FROM prediction_history ORDER BY id DESC LIMIT 20")]
    except (OSError, sqlite3.DatabaseError): history=[]
    return render_template("data.html", reports=reports, source_issues=source_issues, database=Path(app.config["DATABASE"]).name, history=history, data_status=dataset_status)

@app.get("/api/health")
def health():
    status=inspect_dataset(app.config["DATABASE"])
    return jsonify({"status":"ok","data_status":status["status"],"database":Path(app.config["DATABASE"]).name})

@app.get("/api/options/<game>")
def options(game):
    data=bundle(); ts=data["tournaments"]; teams=data["teams"]
    if not ts.empty: ts=ts[ts.game.astype(str).str.casefold()==game.casefold()]
    if not teams.empty: teams=teams[teams.game.astype(str).str.casefold()==game.casefold()]
    return jsonify({"tournaments":ts.to_dict("records"),"teams":teams.to_dict("records")})

@app.get("/api/games")
def games_api():
    return jsonify([{"id": name, "name": name, "enabled": bool(cfg.get("enabled", False)), "drop_prediction": bool(cfg.get("drop_prediction", False))} for name, cfg in GAMES.items()])

@app.get("/api/tournaments")
def tournaments_api():
    game=request.args.get("game", "BGMI"); df=bundle()["tournaments"]
    if not df.empty: df=df[df.game.astype(str).str.casefold()==game.casefold()]
    return jsonify(df.to_dict("records"))

@app.get("/api/teams")
def teams_api():
    game=request.args.get("game", "BGMI"); tournament_id=request.args.get("tournament_id", ""); data=bundle(); df=data["teams"]
    if not df.empty: df=df[df.game.astype(str).str.casefold()==game.casefold()]
    if tournament_id and not data["matches"].empty and not data["team_match_stats"].empty:
        mids=set(data["matches"].loc[data["matches"].tournament_id.astype(str)==str(tournament_id),"match_id"].astype(str))
        team_ids=set(data["team_match_stats"].loc[data["team_match_stats"].match_id.astype(str).isin(mids),"team_id"].astype(str))
        df=df[df.team_id.astype(str).isin(team_ids)]
    return jsonify(df.to_dict("records"))

@app.get("/api/contexts")
def contexts_api():
    game=request.args.get("game", "BGMI"); tournament_id=request.args.get("tournament_id", ""); data=bundle(); df=data["matches"]
    if tournament_id and not df.empty: df=df[df.tournament_id.astype(str)==str(tournament_id)]
    elif not df.empty and not data["tournaments"].empty:
        valid=set(data["tournaments"].loc[data["tournaments"].game.astype(str).str.casefold()==game.casefold(),"tournament_id"].astype(str))
        df=df[df.tournament_id.astype(str).isin(valid)]
    nums=sorted(pd.to_numeric(df["match_number"],errors="coerce").dropna().astype(int).unique().tolist()) if "match_number" in df else []
    return jsonify({"maps":sorted(df["map"].dropna().astype(str).unique().tolist()) if "map" in df else [],
                    "stages":sorted(df["stage"].dropna().astype(str).unique().tolist()) if "stage" in df else [],
                    "match_numbers":nums,"next_match_number":max(nums)+1 if nums else 1})

@app.post("/api/predict")
def predict_api():
    payload=request.get_json(silent=True) or {}
    game=str(payload.get("game", "BGMI")); tournament_id=str(payload.get("tournament_id", "")); team_id=str(payload.get("team_id", ""))
    if game not in GAMES: return jsonify({"error":"Choose a supported game."}), 400
    if not tournament_id or not team_id: return jsonify({"error":"Select a tournament and team from the loaded dataset."}), 400
    try:
        before_number=payload.get("before_match_number")
        result=predict_team(scope_bundle(bundle(),game), tournament_id, team_id, payload.get("stage") or "Unknown", payload.get("map") or "Unknown", game=game, before_match_number=int(before_number) if before_number else None)
        if not result["any_model_available"]: return jsonify({"error":"No trained model is available for this dataset. Validate records and train the game models first."}), 503
        with connect(app.config["DATABASE"]) as con:
            con.execute("INSERT INTO prediction_history(game,tournament_id,team_id,payload_json) VALUES(?,?,?,?)", (game,tournament_id,team_id,json.dumps(result)))
        return jsonify(result)
    except InsufficientHistoryError as exc: return jsonify({"error":str(exc)}), 422
    except (ValueError, OSError) as exc: return jsonify({"error":str(exc)}), 400
    except sqlite3.DatabaseError as exc: return jsonify({"error":"SQLite could not save this prediction: " + str(exc)}), 503
    except Exception:
        app.logger.exception("Unexpected prediction failure")
        return jsonify({"error":"Prediction failed unexpectedly. Check the application log for details."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
