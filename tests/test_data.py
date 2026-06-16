"""Tests for data loading, schema validation and synthetic generation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing.data_loader import (
    EXPECTED_COLUMNS,
    generate_synthetic_data,
    load_data,
    validate_schema,
)
from src.utils.config import settings


def test_generate_synthetic_data_shape_and_schema(tmp_path):
    path = tmp_path / "sample.csv"
    df = generate_synthetic_data(n_samples=1000, fraud_ratio=0.05, save_path=path)
    assert len(df) == 1000
    assert list(df.columns) == EXPECTED_COLUMNS
    assert path.exists()


def test_generate_synthetic_data_has_both_classes(tmp_path):
    df = generate_synthetic_data(
        n_samples=2000, fraud_ratio=0.05, save_path=tmp_path / "s.csv"
    )
    classes = set(df[settings.target_column].unique())
    assert classes == {0, 1}


def test_validate_schema_passes_for_valid_frame(sample_df):
    validate_schema(sample_df)  # should not raise


def test_validate_schema_raises_for_missing_columns():
    bad = pd.DataFrame({"Time": [1.0], "Amount": [2.0]})
    with pytest.raises(ValueError):
        validate_schema(bad)


def test_load_data_reads_saved_sample(sample_df):
    loaded = load_data(settings.sample_data_path)
    assert len(loaded) == len(sample_df)
    assert settings.target_column in loaded.columns


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.csv")
