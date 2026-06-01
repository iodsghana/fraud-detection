"""
Inference for the Home Credit application fraud/risk screening model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from features import add_application_features, align_to_training_features

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fraud_model.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"


def decision(probability: float, threshold: float) -> str:
    if probability < threshold * 0.5:
        return "APPROVE"
    if probability < threshold:
        return "REVIEW"
    return "DECLINE"


class FraudModelRegistry:
    _artifact = None
    _metadata = None

    @classmethod
    def load(cls):
        if cls._artifact is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python src/train.py`.")
            cls._artifact = joblib.load(MODEL_PATH)
        if cls._metadata is None and META_PATH.exists():
            with open(META_PATH, encoding="utf-8") as file:
                cls._metadata = json.load(file)
        return cls._artifact, cls._metadata

    @classmethod
    def reload(cls):
        cls._artifact = None
        cls._metadata = None
        return cls.load()


def prepare(records: list[dict], artifact: dict) -> tuple[pd.DataFrame, pd.Series]:
    df = add_application_features(pd.DataFrame(records))
    base = align_to_training_features(df, artifact["features"])
    matrix = artifact["raw_preprocessor"].transform(base)
    anomaly = -artifact["isolation_forest"].score_samples(matrix)
    return base.assign(anomaly_score=anomaly), pd.Series(anomaly)


def predict(data: dict) -> dict:
    artifact, metadata = FraudModelRegistry.load()
    X, anomaly = prepare([data], artifact)
    probability = float(artifact["classifier"].predict_proba(X)[:, 1][0])
    threshold = float(artifact["threshold"])
    return {
        "fraud_risk_probability": round(probability, 4),
        "decision": decision(probability, threshold),
        "anomaly_score": round(float(anomaly.iloc[0]), 4),
        "model_version": metadata["sha256"][:12] if metadata else "unknown",
    }


def predict_batch(records: list[dict]) -> list[dict]:
    artifact, metadata = FraudModelRegistry.load()
    X, anomaly = prepare(records, artifact)
    probabilities = artifact["classifier"].predict_proba(X)[:, 1]
    threshold = float(artifact["threshold"])
    sha = metadata["sha256"][:12] if metadata else "unknown"
    return [
        {
            "fraud_risk_probability": round(float(probability), 4),
            "decision": decision(float(probability), threshold),
            "anomaly_score": round(float(score), 4),
            "model_version": sha,
        }
        for probability, score in zip(probabilities, anomaly)
    ]


def explain(data: dict) -> dict:
    artifact, _ = FraudModelRegistry.load()
    X, _ = prepare([data], artifact)
    try:
        result = artifact["classifier"].named_steps["model"].predict_proba(
            artifact["classifier"].named_steps["prep"].transform(X)
        )
    except Exception as exc:
        return {"error": f"Explanation unavailable: {exc}"}

    probability = float(result[:, 1][0])
    return {
        "summary": "Permutation importance is generated during training in monitoring/feature_importance.json.",
        "fraud_risk_probability": round(probability, 4),
    }
