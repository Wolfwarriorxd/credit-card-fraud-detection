"""Candidate model definitions.

Three classifiers are compared: Logistic Regression (a strong, interpretable
linear baseline), Random Forest (a bagged tree ensemble) and XGBoost (a
gradient-boosted tree ensemble that typically wins on tabular data).

When SMOTE is used to balance the training set, cost-sensitive learning is
disabled to avoid *double* correcting for imbalance; when SMOTE is disabled the
models fall back to class weighting / ``scale_pos_weight``.
"""

from __future__ import annotations

from typing import Dict

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.utils.config import settings


def build_models(
    use_class_weight: bool = False,
    scale_pos_weight: float = 1.0,
) -> Dict[str, ClassifierMixin]:
    """Construct the dictionary of candidate models.

    Parameters
    ----------
    use_class_weight:
        When ``True`` the linear/forest models use ``class_weight="balanced"``
        and XGBoost uses ``scale_pos_weight``.
    scale_pos_weight:
        The ratio of negative to positive samples, used by XGBoost when cost
        sensitive learning is enabled.
    """
    class_weight = "balanced" if use_class_weight else None
    xgb_spw = scale_pos_weight if use_class_weight else 1.0

    models: Dict[str, ClassifierMixin] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=settings.random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=settings.random_state,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=xgb_spw,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=settings.random_state,
        ),
    }
    return models
