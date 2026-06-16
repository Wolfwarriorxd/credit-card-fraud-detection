"""Inference layer.

The :class:`FraudPredictor` loads the serialised model bundle (model +
preprocessor + metadata) once and exposes a simple prediction API that accepts
either a single transaction (mapping) or a batch (``pandas.DataFrame``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

Transaction = Dict[str, float]

# Raw input columns expected from a client (engineered features are derived).
RAW_INPUT_COLUMNS: List[str] = ["Time"] + settings.v_features + ["Amount"]


class FraudPredictor:
    """Loads a trained bundle and produces fraud probabilities."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None) -> None:
        self.model_path = Path(model_path) if model_path else settings.best_model_path
        self._bundle: Optional[dict] = None

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def load(self) -> "FraudPredictor":
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {self.model_path}. "
                "Train a model first with `python main.py train`."
            )
        self._bundle = joblib.load(self.model_path)
        logger.info(
            "Loaded model '%s' (version %s)",
            self._bundle.get("model_name"),
            self._bundle.get("version"),
        )
        return self

    def _ensure_loaded(self) -> dict:
        if self._bundle is None:
            self.load()
        assert self._bundle is not None
        return self._bundle

    # ------------------------------------------------------------------ #
    # Metadata accessors
    # ------------------------------------------------------------------ #
    @property
    def model_name(self) -> str:
        return self._ensure_loaded().get("model_name", "unknown")

    @property
    def version(self) -> str:
        return self._ensure_loaded().get("version", "unknown")

    @property
    def threshold(self) -> float:
        return float(self._ensure_loaded().get("threshold", settings.decision_threshold))

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _to_frame(self, transaction: Union[Transaction, pd.DataFrame]) -> pd.DataFrame:
        if isinstance(transaction, pd.DataFrame):
            frame = transaction.copy()
        else:
            frame = pd.DataFrame([transaction])
        missing = [c for c in RAW_INPUT_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing required input fields: {missing}")
        return frame

    def predict_proba(
        self, transaction: Union[Transaction, pd.DataFrame]
    ) -> np.ndarray:
        bundle = self._ensure_loaded()
        frame = self._to_frame(transaction)
        features = bundle["preprocessor"].transform(frame)
        return bundle["model"].predict_proba(features)[:, 1]

    def predict(
        self,
        transaction: Union[Transaction, pd.DataFrame],
        threshold: Optional[float] = None,
    ) -> Dict:
        """Predict fraud for a single transaction mapping.

        Returns a dictionary with the probability, the boolean decision, the
        applied threshold and identifying model metadata.
        """
        proba = float(self.predict_proba(transaction)[0])
        thr = self.threshold if threshold is None else float(threshold)
        return {
            "fraud_probability": proba,
            "is_fraud": bool(proba >= thr),
            "threshold": thr,
            "model_name": self.model_name,
            "model_version": self.version,
        }


# Module-level singleton for serving contexts.
_predictor: Optional[FraudPredictor] = None


def get_predictor() -> FraudPredictor:
    """Return a lazily-instantiated, process-wide predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = FraudPredictor()
    return _predictor
