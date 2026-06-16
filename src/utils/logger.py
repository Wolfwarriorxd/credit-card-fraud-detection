"""Project-wide logging configuration.

Provides a single :func:`get_logger` factory that returns a logger writing to
both the console and a rotating file under ``logs/``.  Handlers are attached
only once per logger name to avoid duplicate log lines.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from src.utils.config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "fraud_detection") -> logging.Logger:
    """Return a configured logger.

    Parameters
    ----------
    name:
        Logger name, typically ``__name__`` of the calling module.
    """
    logger = logging.getLogger(name)

    if logger.handlers:  # already configured
        return logger

    logger.setLevel(settings.log_level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # Rotating file handler (best-effort; never crash on logging setup)
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.log_dir / "app.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:  # pragma: no cover - read-only filesystems etc.
        logger.warning("File logging disabled (could not open log directory).")

    logger.propagate = False
    return logger
