"""Preprocessing orchestration.

The :class:`Preprocessor` bundles the fitted :class:`~sklearn.preprocessing.StandardScaler`
together with the canonical feature ordering, so the exact same transformation
applied at training time can be reapplied at inference time. It is designed to
be serialised alongside the trained model.

The :func:`prepare_training_data` helper wires everything together for the
training entrypoint while guaranteeing that the scaler is fit on the training
split only and that SMOTE is *never* applied to the held-out test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.preprocessing.cleaner import clean_data
from src.preprocessing.feature_engineering import FEATURE_COLUMNS, get_feature_matrix
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Preprocessor:
    """Stateful feature transformer (clean -> engineer -> scale)."""

    def __init__(self) -> None:
        self.scaler: StandardScaler = StandardScaler()
        self.feature_columns: List[str] = list(FEATURE_COLUMNS)
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        features = get_feature_matrix(df)
        self.scaler.fit(features.values)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")
        features = get_feature_matrix(df)
        return self.scaler.transform(features.values)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


@dataclass
class TrainingData:
    """Container for the fully prepared training/test arrays."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: Preprocessor
    feature_columns: List[str]
    n_train_fraud_before_smote: int
    n_train_fraud_after_resample: int


def prepare_training_data(
    df: pd.DataFrame,
    test_size: Optional[float] = None,
    use_smote: Optional[bool] = None,
) -> TrainingData:
    """Clean, split, scale and (optionally) resample the dataset.

    The ordering of operations is critical for avoiding leakage:

    1. Clean the full frame.
    2. Stratified train/test split.
    3. Fit the scaler on the **training** features only.
    4. Apply SMOTE to the **scaled training** data only.
    """
    test_size = settings.test_size if test_size is None else test_size
    use_smote = settings.use_smote if use_smote is None else use_smote

    cleaned = clean_data(df)
    target = settings.target_column
    y = cleaned[target].astype(int).values
    X_df = cleaned.drop(columns=[target])

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        stratify=y,
        random_state=settings.random_state,
    )
    logger.info(
        "Split data -> train: %d (%d fraud) | test: %d (%d fraud)",
        len(y_train),
        int(y_train.sum()),
        len(y_test),
        int(y_test.sum()),
    )

    preprocessor = Preprocessor().fit(X_train_df)
    X_train = preprocessor.transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    n_fraud_before = int(y_train.sum())
    if use_smote and n_fraud_before > 1:
        k_neighbors = min(5, n_fraud_before - 1)
        smote = SMOTE(random_state=settings.random_state, k_neighbors=k_neighbors)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        logger.info(
            "Applied SMOTE -> training set rebalanced to %d samples (%d fraud)",
            len(y_train),
            int(y_train.sum()),
        )
    elif use_smote:
        logger.warning("Too few fraud samples for SMOTE; skipping resampling.")

    return TrainingData(
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        preprocessor=preprocessor,
        feature_columns=list(FEATURE_COLUMNS),
        n_train_fraud_before_smote=n_fraud_before,
        n_train_fraud_after_resample=int(np.asarray(y_train).sum()),
    )
