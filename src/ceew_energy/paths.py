"""Shared paths for repository data and generated artifacts."""

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get(
        "CEEW_PROJECT_ROOT",
        Path(__file__).resolve().parents[2],
    )
).resolve()
