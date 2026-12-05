"""Logging setup shared by every command-line entry point."""

from __future__ import annotations

import logging
import os
import sys

FORMAT = "%(levelname)-7s [%(name)s] %(message)s"


def setup_logging(level: str | int | None = None) -> None:
    """Send log records to stdout in one consistent format.

    The level comes from `level`, else the LOG_LEVEL environment variable, else INFO.
    Run with LOG_LEVEL=WARNING for quiet output or LOG_LEVEL=DEBUG for more detail.
    """
    level = level or os.environ.get("LOG_LEVEL", "INFO")
    logging.basicConfig(level=level, format=FORMAT, stream=sys.stdout, force=True)
