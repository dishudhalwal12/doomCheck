"""Pytest bootstrap: import backend modules from the repo layout, offline.

Sets an isolated SQLite path before `main` is imported (main initializes the
cache DB at import time) so tests never touch a developer's real cache.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_TEST_TMP = Path(tempfile.mkdtemp(prefix="doomfilter-pytest-"))
os.environ["DOOMFILTER_DB_PATH"] = str(_TEST_TMP / "test.db")
os.environ["VERIFICATION_DELAY_SEC"] = "0"
# Keep the /analyze limiter effectively inert across the shared-process suite;
# the dedicated rate-limit test shrinks it explicitly via monkeypatch.
os.environ["ANALYZE_RATE_LIMIT_PER_MIN"] = "100000"
os.environ.pop("DOOMFILTER_API_KEY", None)
os.environ.pop("CORS_ALLOW_ORIGINS", None)
# Forensics/ViT providers must never be contacted by the offline suite.
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
