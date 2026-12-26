"""Canonical paths for the Goal Scoring Brain workspace.

The project directory name contains a hyphen, so this project is deliberately
run as a collection of top-level packages from ``goal-scoring-brain``
rather than imported as a single package from the parent directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = PROJECT_ROOT / "vendor" / "RLS2D-PhysicsGym"
SOURCE_MANIFEST = PROJECT_ROOT / "integration_artifacts" / "source_sha256_before.json"
VENDOR_MANIFEST = PROJECT_ROOT / "integration_artifacts" / "vendor_sha256_after.json"


def ensure_vendor_on_path() -> Path:
    """Make the vendored, unmodified PhysicsGym importable."""
    if not VENDOR_ROOT.is_dir():
        raise FileNotFoundError(
            f"vendored PhysicsGym not found at {VENDOR_ROOT}; "
            "copy the release under vendor/RLS2D-PhysicsGym first"
        )
    vendor = str(VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    return VENDOR_ROOT
