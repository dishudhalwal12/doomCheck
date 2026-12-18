"""The offline ablation script must run cleanly and deterministically."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "backend" / "scripts" / "evaluate_benchmark.py"


def test_evaluate_benchmark_script_runs_cleanly():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    # Summary table: baseline vs Doom Check on the curated profile suite.
    assert "Baseline (Wvolf alone" in out
    assert "Doom Check Dual-Track + Cross-Modal Fusion" in out
    assert "100.0%" in out  # Doom Check accuracy on the curated suite
    assert "80.0%" in out  # baseline FPR (broadcast spikes)
    assert "0.0%" in out  # Doom Check FPR
    # Verified live-profile cases are present with their fused verdicts.
    assert "EmXDVPaS-PQ" in out and "0.941" in out
    assert "cQ54GDm1eL0" in out and "0.910" in out
    assert "AUTHENTIC" in out and "DEEPFAKE_DETECTED" in out
    # No-dilution guards and both provenance flavours are covered.
    assert "no-dilution guard" in out
    assert "TrainedAlgorithmicMedia" in out
    assert "digitalCapture" in out
