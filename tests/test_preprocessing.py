"""Tests for cleaning, feature engineering and the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.cleaner import clean_data
from src.preprocessing.feature_engineering import (
    FEATURE_COLUMNS,
    engineer_features,
    get_feature_matrix,
)
from src.preprocessing.preprocessor import Preprocessor, prepare_training_data
from src.utils.config import settings


def test_clean_data_removes_duplicates(sample_df):
    doubled = pd.concat([sample_df, sample_df.head(10)], ignore_index=True)
    cleaned = clean_data(doubled)
    assert len(cleaned) <= len(sample_df)


def test_clean_data_imputes_nulls(sample_df):
    dirty = sample_df.copy()
    dirty.loc[0, "Amount"] = np.nan
    cleaned = clean_data(dirty)
    assert not cleaned["Amount"].isna().any()


def test_engineer_features_adds_columns(sample_df):
    out = engineer_features(sample_df)
    assert "Amount_log" in out.columns
    assert "Hour" in out.columns
    assert (out["Hour"] >= 0).all() and (out["Hour"] <= 23).all()


def test_feature_matrix_ordering(sample_df):
    matrix = get_feature_matrix(sample_df)
    assert list(matrix.columns) == FEATURE_COLUMNS


def test_preprocessor_fit_transform_shapes(sample_df):
    pre = Preprocessor()
    transformed = pre.fit_transform(sample_df)
    assert transformed.shape == (len(sample_df), len(FEATURE_COLUMNS))
    # StandardScaler -> approximately zero mean per column on the fit data.
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-6)


def test_prepare_training_data_no_test_leakage_from_smote(sample_df):
    prepared = prepare_training_data(sample_df, test_size=0.2, use_smote=True)
    # Test set must keep the original imbalance (SMOTE only touches train).
    fraud_rate_test = prepared.y_test.mean()
    assert fraud_rate_test < 0.2
    # Training set should be (near) balanced after SMOTE.
    fraud_rate_train = prepared.y_train.mean()
    assert fraud_rate_train > 0.4


def test_prepare_training_data_split_sizes(sample_df):
    prepared = prepare_training_data(sample_df, test_size=0.25, use_smote=False)
    total = len(prepared.y_train) + len(prepared.y_test)
    assert total == len(clean_data(sample_df))
    assert prepared.X_train.shape[1] == len(FEATURE_COLUMNS)
