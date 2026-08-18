def aggregate_predictions(predictions):
    """Combine frame-level predictions into a final score."""
    if not predictions:
        return {"score": 0.0, "label": "unknown"}
    score = sum(predictions) / len(predictions)
    return {"score": score, "label": "fake" if score >= 0.5 else "real"}
