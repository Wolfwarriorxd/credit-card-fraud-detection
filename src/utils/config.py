"""Centralised configuration for the Credit Card Fraud Detection project.

All tunable parameters are exposed through a single immutable ``Settings``
object that is populated from environment variables (with sensible defaults).
A ``.env`` file at the project root is loaded automatically when present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

try:  # python-dotenv is optional at import time but listed in requirements
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a convenience, not a hard dep
    pass


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #
# ``config.py`` lives at <root>/src/utils/config.py -> three parents up = root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def _env_path(key: str, default: Path) -> Path:
    value = os.getenv(key)
    return Path(value).expanduser().resolve() if value else default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable, environment-driven application settings."""

    # Reproducibility
    random_state: int = _env_int("RANDOM_STATE", 42)

    # Filesystem layout
    project_root: Path = PROJECT_ROOT
    data_dir: Path = _env_path("DATA_DIR", PROJECT_ROOT / "data")
    models_dir: Path = _env_path("MODELS_DIR", PROJECT_ROOT / "models")
    figures_dir: Path = _env_path("FIGURES_DIR", PROJECT_ROOT / "models" / "figures")
    registry_dir: Path = _env_path(
        "REGISTRY_DIR", PROJECT_ROOT / "models" / "registry"
    )

    # Data files
    raw_data_filename: str = os.getenv("RAW_DATA_FILENAME", "creditcard.csv")
    sample_data_filename: str = os.getenv(
        "SAMPLE_DATA_FILENAME", "creditcard_sample.csv"
    )

    # Model artifact pointers
    best_model_filename: str = os.getenv("BEST_MODEL_FILENAME", "best_model.joblib")
    metadata_filename: str = os.getenv("METADATA_FILENAME", "model_metadata.json")

    # Target / column configuration
    target_column: str = os.getenv("TARGET_COLUMN", "Class")

    # Modelling parameters
    test_size: float = _env_float("TEST_SIZE", 0.2)
    decision_threshold: float = _env_float("DECISION_THRESHOLD", 0.5)
    selection_metric: str = os.getenv("SELECTION_METRIC", "pr_auc")
    use_smote: bool = os.getenv("USE_SMOTE", "true").lower() == "true"

    # Serving
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = _env_int("API_PORT", 8000)
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    log_dir: Path = _env_path("LOG_DIR", PROJECT_ROOT / "logs")

    # The 28 anonymised PCA components present in the public dataset.
    v_features: List[str] = field(
        default_factory=lambda: [f"V{i}" for i in range(1, 29)]
    )

    @property
    def raw_data_path(self) -> Path:
        return self.data_dir / self.raw_data_filename

    @property
    def sample_data_path(self) -> Path:
        return self.data_dir / self.sample_data_filename

    @property
    def best_model_path(self) -> Path:
        return self.models_dir / self.best_model_filename

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / self.metadata_filename

    def ensure_directories(self) -> None:
        """Create all writable directories used by the project."""
        for directory in (
            self.data_dir,
            self.models_dir,
            self.figures_dir,
            self.registry_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# A single shared instance imported across the codebase.
settings = Settings()
