"""Training pipeline.

Trains and compares all candidate models, selects the best one according to the
configured metric, persists a self-contained model bundle (model + preprocessor
+ metadata) and writes a versioned copy to the model registry.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.preprocessing.data_loader import load_data
from src.preprocessing.preprocessor import TrainingData, prepare_training_data
from src.training.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_pr_curve,
    plot_roc_curve,
    plot_shap_summary,
)
from src.training.models import build_models
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _version_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def train_and_select(
    data_path: Optional[str] = None,
    use_smote: Optional[bool] = None,
) -> Dict:
    """Run the full training pipeline and return a summary dictionary."""
    settings.ensure_directories()
    use_smote = settings.use_smote if use_smote is None else use_smote

    df = load_data(data_path)
    prepared: TrainingData = prepare_training_data(df, use_smote=use_smote)

    # Negative/positive ratio for cost-sensitive learning when SMOTE is off.
    n_pos = max(1, prepared.n_train_fraud_before_smote)
    n_neg = len(prepared.y_train) - int(prepared.y_train.sum())
    scale_pos_weight = float(n_neg / n_pos) if n_pos else 1.0

    models = build_models(
        use_class_weight=not use_smote, scale_pos_weight=scale_pos_weight
    )

    results: Dict[str, Dict[str, float]] = {}
    fitted_models = {}

    for name, model in models.items():
        logger.info("Training model: %s", name)
        model.fit(prepared.X_train, prepared.y_train)
        y_prob = model.predict_proba(prepared.X_test)[:, 1]
        metrics = compute_metrics(
            prepared.y_test, y_prob, settings.decision_threshold
        )
        results[name] = metrics
        fitted_models[name] = model
        logger.info(
            "%s -> precision=%.3f recall=%.3f f1=%.3f roc_auc=%.3f pr_auc=%.3f",
            name,
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"],
            metrics["pr_auc"],
        )

    metric_key = settings.selection_metric
    best_name = max(results, key=lambda n: results[n][metric_key])
    best_model = fitted_models[best_name]
    logger.info(
        "Selected best model: %s (%s=%.4f)",
        best_name,
        metric_key,
        results[best_name][metric_key],
    )

    # ----------------------------- Figures ------------------------------- #
    feature_names = prepared.feature_columns
    best_prob = best_model.predict_proba(prepared.X_test)[:, 1]
    figures = {
        "confusion_matrix": plot_confusion_matrix(
            prepared.y_test, best_prob, settings.decision_threshold, best_name
        ),
        "roc_curve": plot_roc_curve(prepared.y_test, best_prob, best_name),
        "pr_curve": plot_pr_curve(prepared.y_test, best_prob, best_name),
        "feature_importance": plot_feature_importance(
            best_model, feature_names, best_name
        ),
        "shap_summary": plot_shap_summary(
            best_model, prepared.X_test, feature_names, best_name
        ),
        "model_comparison": plot_model_comparison(results),
    }
    figures = {k: (str(v) if v else None) for k, v in figures.items()}

    # --------------------------- Persistence ----------------------------- #
    version = _version_string()
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "preprocessor": prepared.preprocessor,
        "feature_columns": feature_names,
        "threshold": settings.decision_threshold,
        "version": version,
        "metrics": results[best_name],
    }

    metadata = {
        "version": version,
        "best_model": best_name,
        "selection_metric": metric_key,
        "decision_threshold": settings.decision_threshold,
        "use_smote": use_smote,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_names,
        "metrics_per_model": results,
        "best_model_metrics": results[best_name],
        "figures": figures,
        "training_rows": int(len(prepared.y_train)),
        "test_rows": int(len(prepared.y_test)),
    }

    # Latest pointers
    joblib.dump(bundle, settings.best_model_path)
    settings.metadata_path.write_text(json.dumps(metadata, indent=2))
    logger.info("Saved best model bundle to %s", settings.best_model_path)

    # Versioned registry copy
    registry_dir: Path = settings.registry_dir / version
    registry_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, registry_dir / settings.best_model_filename)
    (registry_dir / settings.metadata_filename).write_text(
        json.dumps(metadata, indent=2)
    )
    logger.info("Archived versioned model to %s", registry_dir)

    return metadata


if __name__ == "__main__":  # pragma: no cover
    summary = train_and_select()
    print(json.dumps(summary, indent=2))
