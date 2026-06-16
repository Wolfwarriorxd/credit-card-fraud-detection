"""Data cleaning routines.

Cleaning is deliberately conservative: the public dataset is already largely
clean, so we focus on removing exact duplicates and handling any stray missing
values without distorting the (highly imbalanced) class distribution.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of ``df``.

    Steps
    -----
    1. Drop fully duplicated rows.
    2. Impute any missing numeric values with the column median.
    3. Coerce the target column to integer ``{0, 1}``.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    dropped = initial_rows - len(cleaned)
    if dropped:
        logger.info("Dropped %d duplicate rows", dropped)

    numeric_cols = cleaned.select_dtypes(include="number").columns
    null_counts = cleaned[numeric_cols].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        logger.info("Imputing missing values in columns: %s", list(cols_with_nulls.index))
        for col in cols_with_nulls.index:
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    if settings.target_column in cleaned.columns:
        cleaned[settings.target_column] = (
            cleaned[settings.target_column].round().astype(int)
        )

    return cleaned
