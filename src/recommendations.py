"""Evidence-linked recommendations based on model outputs and team history."""

from statistics import mean


def _as_float_list(value):
    if not isinstance(value, list):
        return []
    cleaned = []
    for item in value:
        try:
            cleaned.append(float(item))
        except (TypeError, ValueError):
            continue
    return cleaned


def summarize_prediction_signal(prediction: dict) -> dict:
    stats = prediction.get("historical_stats", {}) or {}
    outputs = prediction.get("predictions", {}) or {}
    recent_placements = _as_float_list(stats.get("recent_placements", []))
    historical_matches = int(prediction.get("historical_matches", 0) or 0)
    avg_placement = stats.get("avg_placement")
    trend = stats.get("placement_trend", "stable")
    strategy_conf = outputs.get("strategy", {}).get("confidence")
    win_probability = outputs.get("win", {}).get("probability")

    if historical_matches < 5:
        confidence_label = "low data"
    elif strategy_conf is not None and float(strategy_conf) >= 0.70:
        confidence_label = "high confidence"
    elif trend == "declining" or (recent_placements and mean(recent_placements) > 10):
        confidence_label = "volatile trend"
    else:
        confidence_label = "high confidence" if (win_probability is not None and float(win_probability) >= 0.60) else "volatile trend"

    risk_warning = False
    risk_message = ""
    if historical_matches < 5:
        risk_warning = True
        risk_message = "Risk warning: current data is sparse, so the team trend is less reliable than a full tournament sample."
    elif avg_placement is not None and float(avg_placement) > 8:
        risk_warning = True
        risk_message = "Risk warning: the team is showing a weak average placement trend and may be underperforming in recent matches."
    elif trend == "declining":
        risk_warning = True
        risk_message = "Risk warning: recent form is declining, and the squad may need sharper objective discipline before the next match."

    strategy_label = outputs.get("strategy", {}).get("label", "Balanced")
    if trend == "declining":
        strategy_suggestion = f"Recent form suggests a more measured {strategy_label.lower()} start. Prioritize structure and controlled engagements until the team stabilizes."
    elif strategy_label == "Aggressive":
        strategy_suggestion = "Recent form supports aggression when the team is ahead, but avoid forcing early fights after a slow start."
    elif strategy_label == "Placement-focused":
        strategy_suggestion = "Recent form supports survival-first play; keep resource timing disciplined and avoid unnecessary rotations."
    else:
        strategy_suggestion = "Recent form suggests a balanced approach: combine stable positioning with opportunistic fights rather than forcing control fights."

    map_name = (prediction.get("team_context") or {}).get("map_name") or "the current map"
    if "Erangel" in str(map_name):
        tactical_recommendation = "Tactical recommendation by map: on Erangel, fight for early control of the rotation lane and avoid overcommitting on the final circle unless the team already has positioning advantage."
    elif "Miramar" in str(map_name):
        tactical_recommendation = "Tactical recommendation by map: on Miramar, use long sightlines to hold angles and delay risky pushes until the team has a stronger late-zone advantage."
    elif "Livik" in str(map_name):
        tactical_recommendation = "Tactical recommendation by map: on Livik, keep rotations quick and avoid drawn-out engagements; shorter sightlines reward speed and timing discipline."
    else:
        tactical_recommendation = "Tactical recommendation by map: prioritize stable rotation timing, high-value fights, and objective awareness rather than forcing contested engagements early."

    if trend == "declining":
        improvement_message = "What to improve to become a stronger team: tighten rotation discipline, improve late-zone decision-making, and convert more controlled fights into stable placements before pushing high-risk engagements."
    elif strategy_label == "Aggressive":
        improvement_message = "What to improve to become a stronger team: reduce forced early fights, improve utility timing, and prioritize safer rotations to turn aggression into consistent finishes."
    elif strategy_label == "Placement-focused":
        improvement_message = "What to improve to become a stronger team: increase active map pressure, improve timing in mid-game rotations, and turn survival-first play into smarter late-zone entries."
    else:
        improvement_message = "What to improve to become a stronger team: sharpen objective timing, improve clutch decision-making, and keep a more consistent balance between aggression and survival in every rotation."

    return {
        "confidence_label": confidence_label,
        "risk_warning": risk_warning,
        "risk_message": risk_message,
        "strategy_suggestion": strategy_suggestion,
        "tactical_recommendation": tactical_recommendation,
        "improvement_message": improvement_message,
    }


def generate_recommendations(prediction: dict) -> list[dict]:
    stats = prediction.get("historical_stats", {}) or {}
    outputs = prediction.get("predictions", {}) or {}
    rec = []
    summary = summarize_prediction_signal(prediction)

    rec.append({
        "type": "tactical",
        "text": summary["tactical_recommendation"],
        "label": "Map plan",
    })
    rec.append({
        "type": "strategy",
        "text": summary["strategy_suggestion"],
        "label": "Recent form",
    })

    style = outputs.get("strategy", {}).get("label")
    if style == "Aggressive":
        if stats.get("avg_placement", 99) > 8:
            rec.append({"type": "warning", "text": "Historical aggression has not consistently converted into high finishes; review early-fight selection before committing resources.", "label": "Warning"})
        else:
            rec.append({"type": "positive", "text": "Recent aggression has coincided with stronger finishes; preserve the team's established engagement timing and reassess after each zone shift.", "label": "Positive trend"})
    elif style == "Placement-focused":
        rec.append({"type": "advice", "text": "The model detects a placement-focused pattern; maintain the team's historically stronger survival approach and avoid forcing low-value engagements.", "label": "Advice"})
    elif style == "Balanced":
        rec.append({"type": "advice", "text": "The model detects a balanced pattern; keep combat and survival decisions aligned with the team's recent placement and damage trends.", "label": "Advice"})

    if summary["risk_warning"]:
        rec.append({"type": "risk", "text": summary["risk_message"], "label": "Risk check"})

    rec.append({
        "type": "improvement",
        "text": summary["improvement_message"],
        "label": "What to improve",
    })

    drop = outputs.get("drop", {}).get("label")
    if drop:
        rec.append({"type": "context", "text": f"{drop} is the most likely historical drop profile in the model; compare it with the current lobby context before choosing a route.", "label": "Context"})

    if prediction.get("feature_importance"):
        top = prediction["feature_importance"][0]
        rec.append({"type": "signal", "text": f"The strongest validation signal is {top['feature']} ({top['importance']*100:.1f}% of normalized positive permutation importance); review it alongside this team's history.", "label": "Signal"})

    return rec
