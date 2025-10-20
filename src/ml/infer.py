import pandas as pd
from joblib import load
from typing import Tuple


def load_pipeline(path: str = 'models/pipeline.joblib'):
    """Load a saved sklearn Pipeline (scaler + model)."""
    try:
        return load(path)
    except Exception:
        return None


def load_model(path: str = 'models/best_model.joblib'):
    """Fallback loader for separate model artifact."""
    return load(path)


def predict(pipeline, model, scaler, feature_cols, record: dict) -> Tuple[float, int]:
    """Given a single record as dict, return probability and predicted label for top3 (binary).

    - If `pipeline` is provided, it will be used (pipeline expects full transform + predict_proba).
    - Otherwise falls back to `scaler` + `model`.
    """
    df = pd.DataFrame([record])
    X = df[feature_cols]

    if pipeline is not None:
        proba = pipeline.predict_proba(X)[:, 1]
    else:
        X_scaled = scaler.transform(X)
        proba = model.predict_proba(X_scaled)[:, 1]

    pred = (proba >= 0.5).astype(int)
    return float(proba[0]), int(pred[0])
