from src.recommendations import summarize_prediction_signal, generate_recommendations

prediction = {
    'historical_matches': 6,
    'historical_stats': {
        'avg_placement': 11.5,
        'avg_kills': 4.0,
        'avg_damage': 160.0,
        'avg_survival_time': 180.0,
        'avg_points': 10.0,
        'wins': 1,
        'recent_placements': [12, 15, 11, 16, 14],
        'recent_kills': [5, 3, 2, 6, 4],
        'recent_points': [12, 10, 8, 9, 6],
        'placement_trend': 'declining',
    },
    'predictions': {
        'strategy': {'label': 'Aggressive', 'confidence': 0.72},
        'win': {'probability': 0.64},
    },
    'team_context': {'map_name': 'Erangel', 'stage': 'League Stage'},
    'feature_importance': [{'feature': 'damage', 'importance': 0.41}],
}
summary = summarize_prediction_signal(prediction)
recs = generate_recommendations(prediction)
text = '\n'.join(item['text'] if isinstance(item, dict) else item for item in recs)
assert summary['confidence_label'] in {'high confidence', 'volatile trend', 'low data'}
assert summary['risk_warning'] is True
assert 'Erangel' in text
assert 'risk' in text.lower() or 'Risk' in text
print(summary)
print('recommendation_count=', len(recs))
