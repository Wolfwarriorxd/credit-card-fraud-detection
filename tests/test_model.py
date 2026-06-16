"""Tests for model construction, metrics and the inference predictor."""

from __future__ import annotations

import numpy as np

from src.inference.predictor import RAW_INPUT_COLUMNS, FraudPredictor
from src.training.evaluate import compute_metrics
from src.training.models import build_models
from src.utils.config import settings


def test_build_models_returns_three_candidates():
    models = build_models()
    assert set(models) == {"logistic_regression", "random_forest", "xgboost"}


def test_compute_metrics_ranges():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.6])
    metrics = compute_metrics(y_true, y_prob, threshold=0.5)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["true_positives"] + metrics["false_negatives"] == 3


def test_training_produces_artifacts(trained_metadata):
    assert settings.best_model_path.exists()
    assert settings.metadata_path.exists()
    assert trained_metadata["best_model"] in {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    assert trained_metadata["best_model_metrics"]["roc_auc"] > 0.5


def test_predictor_roundtrip(trained_metadata):
    predictor = FraudPredictor().load()
    transaction = {col: 0.0 for col in RAW_INPUT_COLUMNS}
    transaction["Amount"] = 100.0
    transaction["Time"] = 1000.0
    result = predictor.predict(transaction)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert isinstance(result["is_fraud"], bool)
    assert result["model_name"] == trained_metadata["best_model"]


def test_predictor_detects_fraud_signal(trained_metadata):
    """A transaction matching the injected fraud pattern should score higher."""
    predictor = FraudPredictor().load()
    genuine = {col: 0.0 for col in RAW_INPUT_COLUMNS}
    genuine["Amount"] = 50.0
    fraud_like = {col: 0.0 for col in RAW_INPUT_COLUMNS}
    for v in ("V1", "V3", "V4", "V10", "V14", "V17"):
        fraud_like[v] = 2.5
    fraud_like["Amount"] = 300.0
    p_genuine = predictor.predict_proba(genuine)[0]
    p_fraud = predictor.predict_proba(fraud_like)[0]
    assert p_fraud > p_genuine
