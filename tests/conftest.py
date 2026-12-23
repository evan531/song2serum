"""Pytest configuration ensuring numba cache stays inside the workspace."""

from __future__ import annotations

import os
from pathlib import Path

_NUMBA_CACHE_DIR = Path(__file__).resolve().parent.parent / ".pytest_cache" / "numba"
_NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE_DIR))
