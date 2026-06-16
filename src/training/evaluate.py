"""Model evaluation: metrics, plots and SHAP explainability.

All figures are written to ``settings.figures_dir``. Plotting and SHAP failures
are caught and logged so that a missing optional capability never aborts a
training run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid")


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Return the standard classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "threshold": float(threshold),
    }


def _figpath(name: str) -> Path:
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    return settings.figures_dir / name


def plot_confusion_matrix(y_true, y_prob, threshold, model_name) -> Optional[Path]:
    try:
        y_pred = (y_prob >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {model_name}")
        fig.tight_layout()
        path = _figpath(f"confusion_matrix_{model_name}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not plot confusion matrix: %s", exc)
        return None


def plot_roc_curve(y_true, y_prob, model_name) -> Optional[Path]:
    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve - {model_name}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        path = _figpath(f"roc_curve_{model_name}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not plot ROC curve: %s", exc)
        return None


def plot_pr_curve(y_true, y_prob, model_name) -> Optional[Path]:
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(recall, precision, label=f"PR-AUC = {ap:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve - {model_name}")
        ax.legend(loc="upper right")
        fig.tight_layout()
        path = _figpath(f"pr_curve_{model_name}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not plot PR curve: %s", exc)
        return None


def plot_feature_importance(model, feature_names: List[str], model_name) -> Optional[Path]:
    try:
        if hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_)
        elif hasattr(model, "coef_"):
            importances = np.abs(np.asarray(model.coef_).ravel())
        else:
            return None
        order = np.argsort(importances)[::-1][:15]
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(
            x=importances[order],
            y=[feature_names[i] for i in order],
            ax=ax,
            color="#2c7fb8",
        )
        ax.set_xlabel("Importance")
        ax.set_title(f"Top Feature Importances - {model_name}")
        fig.tight_layout()
        path = _figpath(f"feature_importance_{model_name}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not plot feature importance: %s", exc)
        return None


def plot_shap_summary(
    model, X_sample: np.ndarray, feature_names: List[str], model_name: str
) -> Optional[Path]:
    """Generate a SHAP summary bar plot for the given model."""
    try:
        import shap

        sample = X_sample[: min(500, len(X_sample))]
        frame = pd.DataFrame(sample, columns=feature_names)

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(frame)
        else:
            explainer = shap.LinearExplainer(model, frame)
            shap_values = explainer.shap_values(frame)

        # Binary classifiers may return a list (one array per class).
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:  # (n, features, classes)
            shap_values = shap_values[:, :, -1]

        fig = plt.figure()
        shap.summary_plot(
            shap_values, frame, plot_type="bar", show=False, max_display=15
        )
        path = _figpath(f"shap_summary_{model_name}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved SHAP summary plot to %s", path)
        return path
    except Exception as exc:  # pragma: no cover - SHAP is best-effort
        logger.warning("SHAP analysis skipped (%s)", exc)
        return None


def plot_model_comparison(results: Dict[str, Dict[str, float]]) -> Optional[Path]:
    """Bar chart comparing key metrics across all candidate models."""
    try:
        metrics = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
        rows = []
        for model_name, res in results.items():
            for metric in metrics:
                rows.append(
                    {"model": model_name, "metric": metric, "value": res[metric]}
                )
        df = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=df, x="metric", y="value", hue="model", ax=ax)
        ax.set_ylim(0, 1.05)
        ax.set_title("Model Comparison")
        ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        path = _figpath("model_comparison.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not plot model comparison: %s", exc)
        return None
