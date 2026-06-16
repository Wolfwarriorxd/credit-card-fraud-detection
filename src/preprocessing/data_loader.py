"""Data loading utilities.

Handles reading the public credit-card dataset from disk and, crucially,
generating a *schema-compatible* synthetic dataset so the entire pipeline can
be exercised end-to-end before the real ``creditcard.csv`` is downloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS = ["Time"] + settings.v_features + ["Amount", settings.target_column]


def load_data(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load the dataset from a CSV file.

    Parameters
    ----------
    path:
        Optional explicit path. When omitted the configured raw data path is
        used, falling back to the synthetic sample if the raw file is absent.
    """
    if path is None:
        if settings.raw_data_path.exists():
            path = settings.raw_data_path
        elif settings.sample_data_path.exists():
            logger.warning(
                "Raw dataset not found; falling back to synthetic sample at %s",
                settings.sample_data_path,
            )
            path = settings.sample_data_path
        else:
            raise FileNotFoundError(
                "No dataset found. Place 'creditcard.csv' in the data/ directory "
                "or run `python main.py generate-data` to create a sample."
            )

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    validate_schema(df)
    logger.info("Loaded %d rows and %d columns", len(df), df.shape[1])
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the dataframe is missing required columns."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")


def generate_synthetic_data(
    n_samples: int = 20_000,
    fraud_ratio: float = 0.0173,
    random_state: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Generate a synthetic dataset matching the public dataset's schema.

    The fraudulent class is given a slightly shifted distribution on a handful
    of the ``V`` components and larger transaction amounts so that the models
    have a learnable signal. This is *only* for smoke-testing the pipeline.
    """
    rng = np.random.default_rng(
        settings.random_state if random_state is None else random_state
    )
    n_fraud = max(1, int(round(n_samples * fraud_ratio)))
    n_genuine = n_samples - n_fraud

    def _block(n: int, label: int) -> pd.DataFrame:
        data = {"Time": rng.uniform(0, 172_792, size=n)}
        for v in settings.v_features:
            data[v] = rng.normal(0.0, 1.0, size=n)
        if label == 1:
            # Inject separable signal into a few components for the fraud class.
            for v in ("V1", "V3", "V4", "V10", "V14", "V17"):
                data[v] = data[v] + rng.normal(2.2, 0.8, size=n)
            data["Amount"] = np.abs(rng.normal(180.0, 250.0, size=n)) + 1.0
        else:
            data["Amount"] = np.abs(rng.gamma(2.0, 35.0, size=n))
        data[settings.target_column] = np.full(n, label, dtype=int)
        return pd.DataFrame(data)

    df = pd.concat(
        [_block(n_genuine, 0), _block(n_fraud, 1)], ignore_index=True
    )
    df = df.sample(frac=1.0, random_state=settings.random_state).reset_index(drop=True)
    df = df[EXPECTED_COLUMNS]

    if save_path is None:
        save_path = settings.sample_data_path
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(
        "Generated synthetic dataset (%d rows, %d fraud) at %s",
        len(df),
        n_fraud,
        save_path,
    )
    return df
