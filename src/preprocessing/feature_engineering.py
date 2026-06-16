"""Feature engineering.

All transformations here are deterministic, row-wise operations (no fitting),
so they can be applied safely *before* the train/test split without leaking
information between folds.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.utils.config import settings

# Engineered columns appended to the raw V-features.
ENGINEERED_COLUMNS: List[str] = ["Amount", "Amount_log", "Time", "Hour"]

# The full, ordered feature vector consumed by the models.
FEATURE_COLUMNS: List[str] = settings.v_features + ENGINEERED_COLUMNS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a copy of ``df``.

    Engineered features
    -------------------
    ``Amount_log``
        ``log1p`` of the transaction amount to compress its heavy right tail.
    ``Hour``
        Hour-of-day derived from the elapsed-seconds ``Time`` column.
    """
    out = df.copy()

    if "Amount" not in out.columns:
        raise ValueError("Expected an 'Amount' column for feature engineering.")
    if "Time" not in out.columns:
        raise ValueError("Expected a 'Time' column for feature engineering.")

    out["Amount_log"] = np.log1p(out["Amount"].clip(lower=0))
    out["Hour"] = (out["Time"] // 3600) % 24
    return out


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the ordered feature matrix, engineering features as needed."""
    engineered = engineer_features(df)
    missing = [c for c in FEATURE_COLUMNS if c not in engineered.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return engineered[FEATURE_COLUMNS].astype(float)
