"""Shared pytest fixtures.

A small synthetic dataset is generated once per session and a model is trained
from it, producing the artifacts that the inference and API tests rely on.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing.data_loader import generate_synthetic_data
from src.training.train import train_and_select
from src.utils.config import settings


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """A small but learnable synthetic dataset written to the sample path."""
    settings.ensure_directories()
    return generate_synthetic_data(
        n_samples=4000,
        fraud_ratio=0.03,
        save_path=settings.sample_data_path,
    )


@pytest.fixture(scope="session")
def trained_metadata(sample_df) -> dict:
    """Train the full pipeline once and return the resulting metadata."""
    return train_and_select(data_path=str(settings.sample_data_path))
